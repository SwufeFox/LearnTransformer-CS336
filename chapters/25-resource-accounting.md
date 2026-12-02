---
title: '算力和带宽是两本不同的账'
subtitle: 'FLOPs、Memory 与 Roofline'
description: '从 GEMM 的运算量和数据搬运量推导算术强度、性能下界与模型 FLOPs 利用率。'
---

模型有多少参数，不等于一次训练需要多少计算，更不等于它会跑多快。要判断优化是否值得，首先把单位写进类型系统。

## 25.1 三种资源单位

```java title="cs336/Resources.java"
public record Flops(double count) {}
public record Bytes(double count) {}
public record Seconds(double value) {}
public record DevicePeak(
    double flopsPerSecond,
    double bytesPerSecond
) {}
```

FLOP 是一次浮点运算，FLOP/s 是计算吞吐，byte/s 是传输速率；GiB 是容量。一个乘加 FMA 在常见 FLOPs 口径中算两次运算。

## 25.2 逐层给计算记账

考虑 C = A × B，形状为 (M,K) × (K,N)。C 的每个元素需要 K 次乘法以及约 K 次加法。

```java title="cs336/GemmCost.java"
public record GemmShape(int m, int n, int k) {
    Flops compute() {
        return new Flops(2.0 * m * n * k);
    }
    Bytes minimumTraffic(int bytesPerElement) {
        // A、B 各读一次，C 写一次，不读取旧 C
        return new Bytes((double) bytesPerElement *
            ((long)m*k + (long)k*n + (long)m*n));
    }
}
```

对于 M=N=K=4096，BF16：

```stats title="4096 × 4096 GEMM 的资源账" note="不含额外 workspace，假设理想数据复用。"
运算量 | 137.44 GFLOPs
最低矩阵流量 | 96 MiB
算术强度 | 1365.33 FLOPs/byte
```

这里的字节数是理想下界，而不是朴素实现的实际 HBM 流量。不同缓存命中率会改变流量。参数量只有 4096²，计算却还依赖一次处理的输入数量。

## 25.3 Roofline：为什么峰值 TFLOP/s 不够

```java title="cs336/Roofline.java"
Seconds lowerBound(Flops work, Bytes traffic, DevicePeak peak) {
    double computeTime = work.count() / peak.flopsPerSecond();
    double memoryTime = traffic.count() / peak.bytesPerSecond();
    return new Seconds(Math.max(computeTime, memoryTime));
}
```

在理想重叠的条件下，两者的最大值是时间下界；不能当成精确耗时。把 FLOPs 除以字节数，得到 Arithmetic Intensity（算术强度）。

假设设备峰值 100 TFLOP/s、HBM 带宽 1 TB/s，则交叉点为 100 FLOPs/byte。

```data title="假设设备的 Roofline" bars="可实现吞吐 TFLOP/s"
强度 FLOPs/byte | 可实现吞吐 TFLOP/s
1 | 1
10 | 10
50 | 50
100 | 100
500 | 100
```

低强度时主要等数据，高强度时才可能接近计算峰值。即使理论峰值很高，低强度 kernel 也难以使用全部算力。

## 25.4 一个重要反例：矩阵向量乘法

语言模型 decode 通常每条请求一次只计算一个新 Token。对 4096×4096 BF16 权重执行矩阵向量乘法，计算量约 33.55 MFLOPs，仅权重就有 32 MiB。

```java
GemmShape decode = new GemmShape(1, 4096, 4096);
GemmShape prefill = new GemmShape(1024, 4096, 4096);
```

前者强度接近 1 FLOP/byte，后者如果能有效复用权重，则强度显著提高。这是后来区分 prefill 与 decode 的核心原因。增加 batch 也可以让多个请求复用权重，但会带来排队和缓存成本。

## 25.5 小算子为什么也昂贵？

```java
Tensor y = x.add(bias);
Tensor z = y.silu();
Tensor out = z.multiplyElementWise(gate);
```

若每一步独立执行并完整写回 HBM，且 x、bias、gate 均有 n 个 BF16 元素，则读写流量约为 6n + 4n + 6n 字节。融合后只读 x、bias、gate，最后写 out，约 8n 字节。数学计算几乎没变，流量却减少一半。

```mermaid title="融合减少中间张量的搬运"
flowchart LR
  A["x,bias"] --> B["add"] --> C["SiLU"] --> D["multiply"] --> E["out"]
  F["x,bias,gate"] --> G["fused kernel"] --> H["out"]
```

如果中间张量本就留在 cache，实际节省可能较小；训练还要考虑 backward 所需缓存。

## 25.6 推导 6ND

一个拥有 P 个权重的无偏置线性层，每个 Token 前向约 2P FLOPs。反向同时求输入梯度和权重梯度，各需约同量矩阵乘法：

```java
record LinearTrainingCost(long parameters, long tokens) {
    Flops forward() { return new Flops(2.0 * parameters * tokens); }
    Flops backward() { return new Flops(4.0 * parameters * tokens); }
    Flops total() { return new Flops(6.0 * parameters * tokens); }
}
```

将主要线性层加起来，得到常用估计 C ≈ 6ND，其中 N 是每个 Token 参与主要矩阵运算的参数规模，D 是训练 Token 数。

100M 参数、2B Token 的训练约需要 1.2e18 FLOPs。这个公式不精确包含 Attention 的 T² 部分、Embedding 查表、重计算、归约和优化器；长上下文及 MoE 尤其不能盲套总参数量。

## 25.7 MFU：实际训练速度怎么计？

```java title="cs336/MeasuredRun.java"
public record MeasuredRun(long tokens, double elapsedSeconds,
                          Flops estimatedModelWork) {
    double tokensPerSecond() { return tokens / elapsedSeconds; }
    double mfu(DevicePeak peak) {
        return estimatedModelWork.count() /
            (elapsedSeconds * peak.flopsPerSecond());
    }
}
```

Model FLOPs Utilization 是模型口径 FLOPs 与设备理论峰值的比值。包含重计算等额外工作的是不同的利用率口径（常称 HFU）。比较时必须统一 dtype、是否使用稀疏峰值、设备数量、计时范围和 FLOPs 计算方式。

假设实际吞吐为 20000 token/s，100M 参数模型按 6N 算，模型吞吐约 12 TFLOP/s。若设备峰值为 100 TFLOP/s，则 MFU 约 12%，并不是说 GPU 只有 12% 的时间在工作。

## 25.8 Profile 先于优化

```java
record StepBreakdown(double dataMs, double forwardMs,
    double backwardMs, double communicationMs, double optimizerMs) {}
```

实际计时有重叠，不能直接将所有类别当互斥阶段相加。要记录端到端吞吐、peak allocated memory、kernel 时间线，并在稳定运行后取样。先确认瓶颈，才决定融合、提高 batch、重计算或增加设备是否有用。

下一章：从 GPU 的执行和内存层级出发，推导 Tiling 与 Kernel Fusion。

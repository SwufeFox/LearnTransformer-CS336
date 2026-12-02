---
title: '算力和带宽是两本不同的账'
subtitle: 'FLOPs、Memory 与 Roofline'
description: '从 GEMM 的运算量和数据搬运量推导算术强度、性能下界与模型 FLOPs 利用率。'
---

模型有多少参数，不等于一次训练需要多少计算，更不等于它在 GPU 上能跑多快。

上一章我们把精度从 32 位降到了 16 位。但要判断一项优化究竟值不值得做，光靠直觉不够——得先把「算力」和「带宽」这两本账各自算清，而且最好先从把单位写进类型系统开始。

## 25.1 三种资源单位

把性能分析里最容易混用的几个物理量，以及硬件的两条理论天花板，分别定义成强类型 record：

```java title="cs336/Resources.java"
public record Flops(double count) {
}

public record Bytes(double count) {
}

public record Seconds(double value) {
}

public record DevicePeak(
        double flopsPerSecond,
        double bytesPerSecond) {
}
```

记账之前先统一口径：

- `FLOP` 是单次浮点运算，`FLOP/s` 是计算吞吐（每秒能做多少次浮点运算）。
- `byte/s` 是传输速率（带宽），而 `GiB` 是存储容量——两者量纲不同，不能混用。
- 一次乘加融合指令（FMA，即 `a * b + c`）包含一次乘法和一次加法，在常见的 FLOPs 统计口径中算作 2 次运算。

## 25.2 逐层给计算记账

考虑矩阵乘法 `C = A × B`，输入形状分别为 `(M, K)` 和 `(K, N)`。

输出矩阵 `C` 一共有 `M × N` 个元素，其中每一个元素都要对长度为 `K` 的向量做一次点积——需要 `K` 次乘法和约 `K` 次加法，合起来约 `2 * M * N * K` 次浮点运算。而要完成这次乘法，理想情况下至少要把 `A`、`B` 各从显存读一次，再把 `C` 写回去一次。

把这两本账写进 `GemmShape`：

```java title="cs336/GemmCost.java"
public record GemmShape(int m, int n, int k) {

    Flops compute() {
        return new Flops(2.0 * m * n * k);
    }

    Bytes minimumTraffic(int bytesPerElement) {
        // A、B 各读一次，C 写一次，不读取旧 C
        return new Bytes((double) bytesPerElement
                * ((long) m * k + (long) k * n + (long) m * n));
    }
}
```

代入 `M = N = K = 4096` 和 BF16（每个元素 2 字节），账目如下：

```stats title="4096 × 4096 GEMM 的资源账" note="不含额外 workspace，假设理想数据复用。"
运算量 | 137.44 GFLOPs
最低矩阵流量 | 96 MiB
算术强度 | 1365.33 FLOPs/byte
```

这里有两点极易看走眼：

- `96 MiB` 只是**理论最低流量下界**，而不是朴素实现实际的 HBM 流量——片上缓存命中率不同，真实搬运量往往大得多。
- 权重矩阵本身只有 `4096²` 个参数，但计算量和实际算术强度却同时取决于一次送进来多少行输入（即 `M` 的大小）。

## 25.3 Roofline：为什么峰值 TFLOP/s 不够

知道了一步算子需要多少次运算、搬多少字节，硬件跑完它最快需要多久？哪怕计算和访存能够完美重叠，耗时也至少受限于两者中较慢的那一个：

```java title="cs336/Roofline.java"
Seconds lowerBound(Flops work, Bytes traffic, DevicePeak peak) {
    double computeTime = work.count() / peak.flopsPerSecond();
    double memoryTime = traffic.count() / peak.bytesPerSecond();
    return new Seconds(Math.max(computeTime, memoryTime));
}
```

在理想重叠的条件下，`Math.max(computeTime, memoryTime)` 给出了运行时间的理论下界（注意它只是下界，不能直接当成精确耗时）。

把计算量除以搬运量，得到一个关键指标——**Arithmetic Intensity（算术强度）**，单位是 `FLOPs/byte`。它回答的问题很直白：「每从显存里搬来一个字节，平均能顺手做多少次浮点运算？」

假设一台设备的算力峰值是 `100 TFLOP/s`，HBM 带宽是 `1 TB/s`，两者的交叉拐点正好在 `100 FLOPs/byte`：

```data title="假设设备的 Roofline" bars="可实现吞吐 TFLOP/s"
强度 FLOPs/byte | 可实现吞吐 TFLOP/s
1 | 1
10 | 10
50 | 50
100 | 100
500 | 100
```

从这张表能看出屋顶线（Roofline）模型的全部直觉：

- **低于拐点（Memory-bound）**：算术强度低时，吞吐被带宽按比例锁死，算子主要时间都在等数据，理论算力峰值再高也吃不满。
- **高于拐点（Compute-bound）**：算术强度高时，搬运不再拖后腿，算子才有机会逼近硬件的计算峰值。

## 25.4 一个重要反例：矩阵向量乘法

拿算术强度这把尺子量一下推理阶段，会立刻看到一个非常反直觉的事实。

语言模型在 decode（逐词生成）阶段，每条请求每次通常只处理一个新 Token（`M = 1`）。对一块 `4096 × 4096` 的 BF16 权重执行矩阵向量乘法，计算量大约只有 `33.55 MFLOPs`，但光把这组权重从 HBM 读进来一次就得搬 `32 MiB`：

```java
GemmShape decode = new GemmShape(1, 4096, 4096);
GemmShape prefill = new GemmShape(1024, 4096, 4096);
```

对比两个形状的命运：

- `decode` 的算术强度接近 `1 FLOP/byte`，远远掉在硬件拐点左侧，几乎完全是在等权重搬运，算力大量闲置。
- `prefill` 一次喂入 `1024` 个 Token，只要能把读进来的权重有效复用在这 `1024` 个输入上，算术强度就会一下子抬高几个数量级。

这就是后续推理系统必须区分 prefill 与 decode 的根本原因。当然，通过增大 batch 把多条请求凑到一起，同样能让多个请求复用同一份权重，但代价是增加排队等待和 KV Cache 成本。

## 25.5 小算子为什么也昂贵？

除了 `M = 1` 的矩阵乘法，Transformer 里还到处都是激活函数、偏置加法、门控乘法这类逐元素小算子。它们没多少 FLOPs，为什么经常成为性能瓶颈？看下面三行连续操作：

```java
Tensor y = x.add(bias);
Tensor z = y.silu();
Tensor out = z.multiplyElementWise(gate);
```

假设 `x`、`bias`、`gate` 各有 `n` 个 BF16 元素（每个张量 `2n` 字节）。

如果每一步都作为独立算子执行并把中间结果写回 HBM：`add` 读两个写一个（`6n` 字节），`silu` 读一个写一个（`4n` 字节），`multiplyElementWise` 再读两个写一个（`6n` 字节），总流量大约是 `6n + 4n + 6n = 16n` 字节。

如果把三步融合成一个算子，只从 HBM 读一次 `x`、`bias` 和 `gate`，中间结果留在片上算完，最后只写回 `out`，总流量立刻降到约 `8n` 字节——数学计算几乎一点没少，HBM 搬运量却减了一半。

```mermaid title="融合减少中间张量的搬运"
flowchart LR
  A["x,bias"] --> B["add"] --> C["SiLU"] --> D["multiply"] --> E["out"]
  F["x,bias,gate"] --> G["fused kernel"] --> H["out"]
```

不过也要注意边界：如果中间张量本来就足够小、能够稳稳留在硬件 cache 里，融合省下的流量就会有限；而在训练阶段做算子融合时，还得同时评估反向传播是否需要保留这些中间结果。

## 25.6 推导 6ND

把各层主要线性运算加起来，就能推导出估算大模型训练总计算量的常用公式 `C ≈ 6ND`。

对于一个拥有 `P` 个权重的无偏置线性层，前向传播处理每个 Token 大约需要 `2P` 次浮点运算。反向传播时，既要计算对输入的梯度，又要计算对权重的梯度，两者各自需要一次与前向同等规模的矩阵乘法，也就是 `4P` 次运算：

```java
record LinearTrainingCost(long parameters, long tokens) {

    Flops forward() {
        return new Flops(2.0 * parameters * tokens);
    }

    Flops backward() {
        return new Flops(4.0 * parameters * tokens);
    }

    Flops total() {
        return new Flops(6.0 * parameters * tokens);
    }
}
```

把全模型主要的线性层汇总，就得到了经典估算式 `C ≈ 6ND`：其中 `N` 是每个 Token 参与主要矩阵运算的参数规模，`D` 是训练 Token 总数。

按这个公式算，`100M` 参数、训练 `2B` Token 大约需要 `1.2e18` FLOPs。但千万别把这个简账当成精确物理定律——它没有精确包含 Attention 的 `T²` 项、Embedding 查表、重计算、跨卡归约和优化器步；遇到长上下文和 MoE（稀疏激活）模型时，尤其不能盲目套用总参数量。

## 25.7 MFU：实际训练速度怎么计？

有了模型口径的理论计算量，实际训练跑起来之后，就可以用 **MFU（Model FLOPs Utilization）** 来衡量实际吞吐到底发挥出了设备理论峰值的几成：

```java title="cs336/MeasuredRun.java"
public record MeasuredRun(
        long tokens,
        double elapsedSeconds,
        Flops estimatedModelWork) {

    double tokensPerSecond() {
        return tokens / elapsedSeconds;
    }

    double mfu(DevicePeak peak) {
        return estimatedModelWork.count()
                / (elapsedSeconds * peak.flopsPerSecond());
    }
}
```

读懂和对比 MFU 时，有三件事容易踩坑：

- **MFU 与 HFU 是两把尺子**：MFU 的分子只算模型有效 FLOPs；如果把重计算（Recomputation）等额外工作也算进去，得到的则是另一套硬件利用率口径（常称 HFU）。
- **必须对齐对比口径**：不同实验之间比较 MFU 时，必须先对齐计算 `dtype`、是否采用稀疏峰值标称、设备数量、计时范围以及 FLOPs 估算方式。
- **低 MFU 不等于「GPU 在发呆」**：假设实测吞吐为 `20000 token/s`，`100M` 参数模型按 `6N` 折算，模型有效吞吐约 `12 TFLOP/s`；若设备峰值为 `100 TFLOP/s`，MFU 约 `12%`。但这绝不代表 GPU 只有 `12%` 的时间在干活——其余时间可能正消耗在等待内存带宽、小算子调度、重计算或通信上。

## 25.8 Profile 先于优化

写优化代码之前，先把一个训练步拆成几个可观测的耗时维度：

```java
record StepBreakdown(
        double dataMs,
        double forwardMs,
        double backwardMs,
        double communicationMs,
        double optimizerMs) {
}
```

注意，真实运行时各阶段往往存在重叠（例如数据加载与计算重叠、通信与反向传播重叠），不能直接把这几项当成互斥阶段简单相加。

动刀改代码前，应当等系统进入稳定运行状态后再取样，记录端到端吞吐、`peak allocated memory` 和完整的 kernel 时间线。先确认瓶颈到底卡在算力、带宽还是通信，再决定融合算子、增大 batch、开重计算还是增加设备是否真的管用。

下一章：从 GPU 的执行模型和内存层级出发，亲手推导 Tiling 与 Kernel Fusion。

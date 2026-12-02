---
title: '不是每个浮点数都值得存 32 位'
subtitle: 'Floating Point 与 Mixed Precision'
description: '把存储、累加和更新精度拆开，推导 FP16、BF16、主权重与动态 Loss Scaling。'
---

上一章用重计算换显存。这一次直接缩小每个数的存储空间。但把整个训练程序里的 `float` 改成 16 位，并不能得到一个可靠的训练系统：浮点数的范围与精度并不是一回事。

## 24.1 先给浮点格式定义类型

```java title="cs336/DType.java"
public enum DType {
    FP64(11, 52, 8),
    FP32(8, 23, 4),
    FP16(5, 10, 2),
    BF16(8, 7, 2);

    public final int exponentBits;
    public final int fractionBits;
    public final int bytes;

    DType(int exponentBits, int fractionBits, int bytes) {
        this.exponentBits = exponentBits;
        this.fractionBits = fractionBits;
        this.bytes = bytes;
    }
}
```

每种格式另外拥有一位符号。对正规数，指数采用偏置编码，尾数前有隐含的 1。例如 FP16 的指数偏置为 15，指数全零或全一还有次正规数、零、Infinity、NaN 等专门含义。

| 类型 | 指数位 | 尾数位 | 最大有限值 | 最小正正规数 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 8 | 23 | 约 3.40e38 | 约 1.18e-38 |
| FP16 | 5 | 10 | 65504 | 约 6.10e-5 |
| BF16 | 8 | 7 | 约 3.39e38 | 约 1.18e-38 |

指数位决定数量级的范围，尾数位决定同一数量级内能区分多少个数。BF16 并不是精度更高的 FP16，而是用更少的尾数位换取接近 FP32 的范围。次正规数能够表示更小的非零数，但硬件可能选择 flush-to-zero。

## 24.2 用整数保存浮点的编码

Java 的 `short` 是有符号整数，不是 FP16。需要把位模式和数值分开：

```java title="cs336/BFloat16.java"
public record BFloat16(short bits) {
    public float toFloat() {
        int raw = Short.toUnsignedInt(bits) << 16;
        return Float.intBitsToFloat(raw);
    }

    public static BFloat16 fromFloat(float x) {
        int raw = Float.floatToRawIntBits(x);
        if (Float.isNaN(x)) {
            return new BFloat16((short) 0x7fc0);
        }
        // round to nearest, ties to even
        int lsb = (raw >>> 16) & 1;
        int rounded = raw + 0x7fff + lsb;
        return new BFloat16((short) (rounded >>> 16));
    }
}
```

这个 BF16 编解码示例将 FP32 的低 16 位舍入掉，NaN 单独处理。它能够用于 CPU 数值实验，但不会让 JVM 自动获得 GPU 的 BF16 矩阵乘法吞吐。

## 24.3 两种完全不同的错误

```java
BFloat16.fromFloat(1.0001f).toFloat(); // 1.0
```

在 1 附近，FP16 向上的相邻间距是 2^-10，BF16 则是 2^-7。如果每次只给 1 加上 0.0001，保存回 BF16 后，这个更新就消失了。

另一方面，100000 在 FP16 中已经超出最大有限值，按最近舍入会得到 Infinity。这是 overflow，不是普通舍入。

```data title="精度与范围是两个指标" bars="1 附近向上的间距"
格式 | 1 附近向上的间距 | 最大有限值
FP32 | 0.000000119209 | 3.40e38
FP16 | 0.0009765625 | 65504
BF16 | 0.0078125 | 3.39e38
```

## 24.4 一场矩阵乘法可以有三种精度

```java title="cs336/MatmulPrecision.java"
public record MatmulPrecision(
        DType input,
        DType accumulation,
        DType output) {}

var policy = new MatmulPrecision(
    DType.BF16, DType.FP32, DType.BF16);
```

输入以 BF16 存储；矩阵乘积在硬件支持的情况下使用 FP32 累加；最后将结果转换为目标精度。真实累加和舍入行为还取决于具体指令。

为什么累加不能简单用 BF16？

```java
float sum = 1.0f;
for (int i = 0; i < 100; i++) {
    sum = BFloat16.fromFloat(sum + 0.001f).toFloat();
}
// 仍然是 1.0
```

如果在 FP32 中累加，最后只舍入一次，结果就接近 1.1。精度策略控制的是每一个算子的输入、内部计算与输出，而不是给模型整体贴一个标签。

## 24.5 FP32 主权重

```java title="cs336/MixedPrecisionParameter.java"
public record MixedPrecisionParameter(
        Parameter master,
        Tensor computeWeight) {}
```

一种常见训练方案由 Optimizer 更新 FP32 主权重，Forward 使用低精度计算副本。

```java
optimizer.step(lr);
for (MixedPrecisionParameter p : parameters) {
    p.computeWeight().copyFrom(
        p.master().value().cast(DType.BF16));
}
```

这里假定 optimizer 持有主权重，反向得到的梯度已经正确累加到主参数上。小于 BF16 间距的更新能够在 FP32 中保存，并经过多次累积反映到计算副本。其他框架可能直接保留 FP32 参数，通过 autocast 为算子选择精度，不必持久保存一份低精度副本。

```mermaid title="存储与计算精度分离"
flowchart LR
  A["FP32 主权重"] --> B["BF16 计算权重"]
  B --> C["Forward / Backward"]
  C --> D["梯度归约与转换"]
  D --> E["FP32 AdamW"]
  E --> A
```

## 24.6 Loss Scaling

假设某个 FP16 反向中间梯度过小而被舍入为零。根据链式法则，将 Loss 放大 S 倍，反向梯度也会放大 S 倍。只要在 Optimizer 之前除回来，理想实数计算的更新规则就不变。

```java title="cs336/LossScaler.java"
public interface LossScaler {
    double scale();
    void onOverflow();
    void onSuccessfulStep();
}
```

```java
optimizer.zeroGrad();
Loss loss = model.loss(batch);
double scale = scaler.scale();
loss.multiply(scale).backward();

if (allFiniteGradients(parameters)) {
    unscaleGradients(parameters, scale);
    clipGradNorm(parameters, 1.0);
    optimizer.step(lr);
    scaler.onSuccessfulStep();
} else {
    scaler.onOverflow();
    optimizer.zeroGrad();
}
```

动态 Loss Scaling 在成功若干步后可以试着放大 scale，出现非有限梯度时降低它并跳过更新。梯度累积期间必须保持同一个 scale；梯度裁剪发生在 unscale 之后。学习率调度也应明确按成功更新还是尝试次数计步。

BF16 通常不需要这种缩放，因为它的指数范围比较大，但仍会有舍入、非有限数和不稳定训练的问题。

## 24.7 精度是一项显式策略

```java title="cs336/PrecisionPolicy.java"
public record PrecisionPolicy(
    DType weights, DType activations,
    DType reduction, DType optimizerState
) {}
```

| 对象 | 常见策略（依设备与实现而定） |
| --- | --- |
| GEMM | BF16 / FP16 输入，高精度累加 |
| Softmax、RMSNorm、交叉熵 | FP32 中间归约 |
| AdamW moments | FP32 |
| Token ID | 整数 |

FP8 则还需要选择格式、管理张量尺度与饱和；绝不能仅把 dtype 改为 8 bit。低精度是否更快取决于 GPU 是否具有相应的硬件矩阵指令。

本章的 BF16 编码是独立的 Java 示例，其他 Tensor 接口仍为教学规格。参考 [Mixed Precision Training](https://arxiv.org/abs/1710.03740)。

下一章：算力与带宽是两本不同的账。

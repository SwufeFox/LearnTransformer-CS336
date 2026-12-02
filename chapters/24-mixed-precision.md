---
title: '不是每个浮点数都值得存 32 位'
subtitle: 'Floating Point 与 Mixed Precision'
description: '把存储、累加和更新精度拆开，推导 FP16、BF16、主权重与动态 Loss Scaling。'
---

上一章我们用重计算换出了 77% 的激活显存，但每个参数和中间结果依然穿着 `float` 这件 32 位、四个字节的外衣。

这一次，我们直接缩小每个数本身的存储空间。

不过，把整个训练程序里的 `float` 一股脑替换成 16 位，并不能得到一个可靠的训练系统——因为浮点数的「表示范围」和「数值精度」根本不是同一回事。

## 24.1 先给浮点格式定义类型

先把几种常见的浮点格式写进类型系统，看看它们把有限的比特位分别分给了谁：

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

除开表格里的指数位和尾数位，每种格式还额外拥有 1 位符号位（决定正负）：

- **指数位（`exponentBits`）**：采用偏置编码（例如 FP16 的指数偏置为 15），决定这种格式能覆盖多大范围的数量级。
- **尾数位（`fractionBits`）**：对于正规数，尾数前面还带有一个隐含的 `1`，它决定了在同一个数量级内部能区分出多少个不同的数。
- **特殊编码**：当指数全零或全一时，比特位不再按正规数解析，而是留给次正规数、零、`Infinity` 和 `NaN` 等专门含义。

把几种常用格式的关键指标放在一起对比：

| 类型 | 指数位 | 尾数位 | 最大有限值 | 最小正正规数 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 8 | 23 | 约 3.40e38 | 约 1.18e-38 |
| FP16 | 5 | 10 | 65504 | 约 6.10e-5 |
| BF16 | 8 | 7 | 约 3.39e38 | 约 1.18e-38 |

对比表格就能看清一个常被误解的事实：BF16 并不是精度更高的 FP16。相反，它砍掉了 3 位尾数，专门用来换取和 FP32 一样宽的 8 位指数范围。

至于比最小正正规数更小的非零值，虽然理论上可以靠次正规数表示，但具体硬件在执行时可能会选择直接 flush-to-zero（归零处理）。

## 24.2 用整数保存浮点的编码

Java 的 `short` 虽然也是 16 位，但它是带符号整数，而不是 FP16。要在 JVM 里模拟 16 位浮点，首先得把「位模式」和「数值算术」拆开：用 `short` 只管存比特，真要运算时再转回 `float`。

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

因为 BF16 和 FP32 同样拥有 1 位符号位和 8 位指数位，所以 `toFloat()` 只需要把 16 位无符号位模式左移 16 位，低位补零，就刚好拼成了一个合法的 FP32；而 `fromFloat` 则把低 16 位按「最近舍入、偶数优先（round to nearest, ties to even）」舍入掉，并把 `NaN` 单独保留下来。

注意，这个 BF16 编解码示例非常适合拿来做 CPU 数值实验，但它只是位操作模拟，并不会让 JVM 自动获得 GPU 上的 BF16 矩阵乘法吞吐。

## 24.3 两种完全不同的错误

范围和精度各自坏掉时，表现出来的故障模式完全不同。先看精度不够会发生什么：

```java
BFloat16.fromFloat(1.0001f).toFloat(); // 1.0
```

在 `1` 附近，FP16 向上的相邻间距是 `2^-10`（约 `0.000977`），而 BF16 只有 7 位尾数，间距扩大到了 `2^-7`（`0.0078125`）。如果你每次更新只给参数 `1.0` 加上 `0.0001`，存回 BF16 后，这个微小的变化会被直接舍入掉——更新就像从未发生过。

再看范围不够会发生什么：数字 `100000` 已经超出了 FP16 的最大有限值 `65504`，按最近舍入会直接得到 `Infinity`。这是上溢（overflow），和普通舍入误差根本不是同一个量级的问题。

```data title="精度与范围是两个指标" bars="1 附近向上的间距"
格式 | 1 附近向上的间距 | 最大有限值
FP32 | 0.000000119209 | 3.40e38
FP16 | 0.0009765625 | 65504
BF16 | 0.0078125 | 3.39e38
```

## 24.4 一场矩阵乘法可以有三种精度

既然 16 位格式各有短板，实际训练时就不能简单地「全局统一一种精度」，而要把每个算子的输入、内部累加和输出精度拆开来指定：

```java title="cs336/MatmulPrecision.java"
public record MatmulPrecision(
        DType input,
        DType accumulation,
        DType output) {
}

var policy = new MatmulPrecision(DType.BF16, DType.FP32, DType.BF16);
```

在这套策略下，参与乘法的矩阵以 BF16 存储，节省显存和带宽；乘加累加过程在硬件支持的情况下使用 FP32 完成；最后算完再把结果转回 BF16 写回。真实的累加位宽与舍入行为，最终还取决于底层硬件指令的实现细节。

为什么要费劲在中间使用 FP32 累加，而不能直接用 BF16 一路加到底？看下面这个循环就明白了：

```java
float sum = 1.0f;
for (int i = 0; i < 100; i++) {
    sum = BFloat16.fromFloat(sum + 0.001f).toFloat();
}
// 仍然是 1.0
```

每次加法刚做完就截断回 BF16，`0.001f` 每次都跨不过 `1.0` 旁边的舍入台阶，循环一百次后 `sum` 还是 `1.0`。如果在 FP32 中完成全部累加、只在最后舍入一次，结果就接近 `1.1`。

这也是混合精度最重要的设计原则：精度策略控制的是每一个算子的输入、内部计算与输出，而不是给整个模型贴一个一刀切的标签。

## 24.5 FP32 主权重

理解了「小增量容易被 BF16 吞掉」，优化器为什么要留一份 FP32 参数就水到渠成了。先把两份权重的关系写进类型：

```java title="cs336/MixedPrecisionParameter.java"
public record MixedPrecisionParameter(
        Parameter master,
        Tensor computeWeight) {
}
```

在这套经典方案里，Optimizer 永远在精度更高的 FP32 主权重（`master`）上做更新，更新完再把结果转成低精度，同步给 Forward 和 Backward 使用的计算副本（`computeWeight`）：

```java
optimizer.step(lr);
for (MixedPrecisionParameter p : parameters) {
    p.computeWeight().copyFrom(
            p.master().value().cast(DType.BF16));
}
```

使用这套机制时，有几个隐含前提和工程变体需要看清：

- 这里假定 `optimizer` 持有 FP32 主权重，且反向传播得到的梯度已经正确累加到主参数上。
- 每次小于 BF16 间距的微小更新都能安稳保存在 FP32 中，经过多步累积跨过阈值后，再自然反映到低精度计算副本上。
- 其他框架也可能不持久保存一份 `computeWeight`，而是只保留 FP32 参数，在每次算子执行前通过 autocast 按需转换成低精度临时参与计算。

```mermaid title="存储与计算精度分离"
flowchart LR
  A["FP32 主权重"] --> B["BF16 计算权重"]
  B --> C["Forward / Backward"]
  C --> D["梯度归约与转换"]
  D --> E["FP32 AdamW"]
  E --> A
```

## 24.6 Loss Scaling

BF16 靠着 8 位指数避开了大部分溢出问题，但 FP16 的最小正正规数高达 `6.10e-5`。反向传播时，稍微小一点的梯度就可能直接下溢变成零，参数从此停止学习。

解决思路非常巧妙：根据链式法则，只要在反向传播之前把 Loss 乘上一个缩放因子 `S`，整条链路上所有中间梯度都会跟着等比例放大 `S` 倍，从而被拉回到 FP16 能安全表示的区间里；等到真正交给 Optimizer 更新之前，再把所有梯度除以 `S` 还原。在理想实数意义下，参数的更新量完全没有改变。

```java title="cs336/LossScaler.java"
public interface LossScaler {

    double scale();

    void onOverflow();

    void onSuccessfulStep();
}
```

把 `LossScaler` 放进训练步里，完整流程如下：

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

动态 Loss Scaling 在工程上有几条最容易踩坑的细节：

- **自适应升降**：连续成功若干步后，`onSuccessfulStep()` 可以试探着调大 `scale` 以换取更好的下溢保护；一旦检测到非有限梯度（`NaN` 或 `Infinity`），`onOverflow()` 立即调小 `scale`，并清空梯度跳过这一步更新。
- **梯度累积期间禁止改 `scale`**：如果一个 Effective Batch 拆成多个 micro-batch 累积梯度，累积期间必须全程保持同一个 `scale`，否则各 micro-batch 的梯度放大倍数不一致，累加结果就会失真。
- **裁剪必须在还原之后**：`clipGradNorm` 必须发生在 `unscaleGradients` 之后，否则裁剪阈值实际上会随着 `scale` 乱跑。
- **明确调度器步数口径**：某一步因为溢出被跳过后，学习率调度器究竟按「成功更新次数」还是「尝试次数」推进，必须明确约定。

至于 BF16，由于它的指数范围本来就和 FP32 相当，通常不再需要这套 Loss Scaling 流程。不过它依然存在舍入误差、非有限数以及数值不稳定训练的问题，监控和检查仍然不能省。

## 24.7 精度是一项显式策略

把前面所有的设计收拢起来，整个训练系统的混合精度策略其实可以显式地写成一条 record：

```java title="cs336/PrecisionPolicy.java"
public record PrecisionPolicy(
        DType weights,
        DType activations,
        DType reduction,
        DType optimizerState) {
}
```

不同对象在混合精度训练中的典型定位如下：

| 对象 | 常见策略（依设备与实现而定） |
| --- | --- |
| GEMM | BF16 / FP16 输入，高精度累加 |
| Softmax、RMSNorm、交叉熵 | FP32 中间归约 |
| AdamW moments | FP32 |
| Token ID | 整数 |

如果更进一步走到 FP8，事情还会更复杂：除了更窄的位数，还必须选择具体的编码格式、管理张量尺度（scale）与饱和行为，绝不能只是把 `DType` 改成 8 bit 了事。

另外也要记住一条硬件常识：降低精度一定省存储和带宽，但是否真的跑得更快，还要看手头的 GPU 是否具备相应的硬件矩阵指令。

本章的 BF16 编解码是独立的 Java 示例，其余 `Tensor` 与优化器接口仍为教学规格。参考 [Mixed Precision Training](https://arxiv.org/abs/1710.03740)。

下一章：算力与带宽是两本不同的账——到底什么时候算得动、什么时候等数据，我们要学会把账算清楚。

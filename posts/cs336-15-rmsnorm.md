---
title: 稳定尺度，不必归零均值：用强类型 Java 重讲 CS336（十五）
description: 三十层放大 1.5 倍，1.0 就变成 191751；除以 0.5 则一路塌到 1e-9。RMSNorm 只做一件事——把每个向量的尺度按回 1，至于均值归不归零，它不管。
date: 2026-12-14
category: CS336
tags:
  - Java
  - CS336
  - RMSNorm
  - LayerNorm
---

现在我们已经有了 Attention 和位置编码。

理论上可以直接把它们和 MLP 堆起来：

```java
for (TransformerBlock block : blocks) {
    hidden = block.forward(hidden);
}
```

但随着网络加深，隐藏向量的数值尺度会失控。

今天解决这个问题。

## 第十五课：Normalization 与 RMSNorm

### 15.1 数值尺度为什么重要？

假设一个向量经过连续的缩放：

```java
Vector x = new Vector(new double[]{1.0, 2.0});

for (int i = 0; i < 30; i++) {
    x = x.multiply(1.5);
}
```

每一层只放大 1.5 倍：

| 层数 | 第一个元素 |
| --- | --- |
| 0 | 1.0 |
| 5 | 7.59 |
| 10 | 57.67 |
| 20 | 3,325.26 |
| 30 | 191,751.06 |

反过来，每层乘 0.5 就是另一头：

```echarts title="同一个 1.0，两种命运" note="纵轴取对数，所以两条线看起来是对称的直线——这正是「指数级」的样子。" height="320"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 56, "right": 28, "top": 40, "bottom": 40},
  "legend": {"top": 8, "right": 24},
  "xAxis": {"type": "category", "name": "层数", "data": ["0", "2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "22", "24", "26", "28", "30"]},
  "yAxis": {"type": "log", "name": "数值", "min": 0.000000001, "max": 1000000},
  "series": [
    {"name": "×1.5", "type": "line", "showSymbol": false, "data": [1.0, 2.25, 5.0625, 11.3906, 25.6289, 57.665, 129.7463, 291.9293, 656.8408, 1477.8919, 3325.2567, 7481.8276, 16834.1122, 37876.7524, 85222.693, 191751.0592]},
    {"name": "×0.5", "type": "line", "showSymbol": false, "data": [1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625, 0.000244140625, 6.103515625e-05, 1.52587890625e-05, 3.814697265625e-06, 9.5367431640625e-07, 2.384185791015625e-07, 5.960464477539063e-08, 1.4901161193847656e-08, 3.725290298461914e-09, 9.313225746154785e-10]}
  ]
}
```

真实网络不会这么整齐，但这个例子说明了深层网络对尺度的敏感性。

数值过大会让 Softmax 饱和、浮点溢出；数值过小则造成信息和梯度的衰减。上一课讲 √d 缩放时，其实已经在处理同一个问题的另一个来源。

### 15.2 定义 Normalization

```java title="cs336/Normalization.java"
public interface Normalization extends Layer {

    @Override
    Vector forward(Vector input);
}
```

它的形状契约是：

```java
input.dimension() == output.dimension();
```

归一化不改变维度，只调整数值。

最简单的方案是除以向量长度：

```java title="cs336/L2Norm.java"
static double norm(Vector input) {

    double sum = 0.0;

    for (double value : input.values()) {
        sum += value * value;
    }

    return Math.sqrt(sum);
}

static Vector normalize(Vector input) {
    return input.divide(norm(input));
}
```

```java
Vector input = new Vector(new double[]{3, 4});

norm(input);      // 5.0
normalize(input); // [0.6, 0.8]
```

归一化后的向量长度为 1。

但对高维神经网络来说，我们更关心每个元素的典型数值尺度，而不是整个向量的长度。

这就引出了 RMS。

### 15.3 RMS：Root Mean Square

RMS，即均方根：

```java title="cs336/Rms.java"
static double rms(Vector input) {

    double sum = 0.0;

    for (double value : input.values()) {
        sum += value * value;
    }

    double meanSquare = sum / input.dimension();

    return Math.sqrt(meanSquare);
}
```

它与 `norm()` 只差一步：开平方之前先除以维度。

```java
Vector input = new Vector(new double[]{3, 4});

double sum = 3 * 3 + 4 * 4;
// 25.0

double meanSquare = sum / 2;
// 12.5

double rms = Math.sqrt(meanSquare);
// 3.5355
```

为什么不直接算普通平均值？

```java
Vector input = new Vector(new double[]{100, -100});

mean(input); // 0.0
rms(input);  // 100.0
```

平均值让正负元素互相抵消，RMS 不会。这是它能当「尺度尺子」的原因。

### 15.4 第一个 RMSNorm

把所有元素除以 RMS：

```java title="cs336/RmsNorm.java"
static Vector rmsNormalize(Vector input) {

    double scale = rms(input);

    return input.divide(scale);
}
```

```java
Vector input = new Vector(new double[]{3, 4});

Vector output = rmsNormalize(input);

// [0.8485, 1.1314]

rms(output);
// 约等于 1.0
```

```stats title="放大三倍，结果不变" meta="输入 [1, 2, 3] × 3" note="正数倍缩放时，归一化输出完全一致（忽略 epsilon）。"
## 输入
x₀, x₁, x₂ | 3.00, 6.00, 9.00 | 原始 [1,2,3] 放大 3×
输入 RMS | 6.4807 | √(126 / 3)
## 输出
归一化后 | 0.4629, 0.9258, 1.3887 | 各自除以 6.4807
输出 RMS | 1.0000 | 忽略了 epsilon
```

无论输入被放大多少倍，归一化结果都相同（正数倍缩放、忽略 epsilon）。

这意味着我们消除了整体尺度的差异，同时保留了各元素之间的比例关系和向量方向。

### 15.5 Epsilon：防止除零

刚才的实现有一个 bug：

```java
Vector input = new Vector(new double[]{0, 0, 0});

rms(input); // 0.0
```

直接除以零，结果就是 NaN。

所以加一个极小的常数：

```java
double epsilon = 1e-6;

double scale = Math.sqrt(meanSquare(input) + epsilon);
```

注意 epsilon 加在开平方之前。

它不只防止除零，也限制了 RMS 很小时归一化的放大倍数——一个 1e-8 的向量不会被强行拉到 1，而是被拉到某个上限。

### 15.6 为什么 RMSNorm 还需要可训练参数？

如果强制所有向量的 RMS 都等于 1，模型就失去了对各维度尺度的控制权。

所以真正的 RMSNorm 还带一个可训练向量：

```java
Vector gamma; // Shape(hiddenDim)
```

初始值全为 1：

```java
double[] weights = new double[hiddenDim];

Arrays.fill(weights, 1.0);
```

归一化之后逐元素相乘：

```java
Vector normalized = input.divide(scale);

Vector output = normalized.multiplyElementWise(gamma);
```

```java
Vector normalized = ...;   // [0.8485, 1.1314]
Vector gamma = ...;        // [2.0, 0.5]

Vector output = normalized.multiplyElementWise(gamma);

// [1.6970, 0.5657]
```

`gamma` 允许模型通过训练重新控制每个维度的尺度。

所以 RMSNorm 并不强制最终输出的 RMS 等于 1，而是先归一化、再施加可学习的缩放。

这也是为什么它只需要 `hiddenDim` 个参数，而不是更多：它只打算动一个自由度。

### 15.7 完整 Java 实现

```java title="cs336/RMSNorm.java"
public final class RMSNorm implements Normalization {

    private final int dimension;
    private final double epsilon;
    private final double[] gamma;

    public RMSNorm(int dimension, double epsilon) {

        if (dimension <= 0) {
            throw new IllegalArgumentException("dimension 必须为正：" + dimension);
        }

        if (!Double.isFinite(epsilon) || epsilon <= 0.0) {
            throw new IllegalArgumentException("epsilon 必须是正的有限数：" + epsilon);
        }

        this.dimension = dimension;
        this.epsilon = epsilon;
        this.gamma = new double[dimension];

        Arrays.fill(gamma, 1.0);
    }

    @Override
    public Vector forward(Vector input) {

        if (input.dimension() != dimension) {
            throw new IllegalArgumentException(
                    "维度不一致：" + input.dimension() + " vs " + dimension);
        }

        double[] x = input.values();

        double sum = 0.0;

        for (double value : x) {
            sum += value * value;
        }

        double scale = Math.sqrt(sum / dimension + epsilon);

        double[] output = new double[dimension];

        for (int i = 0; i < dimension; i++) {
            output[i] = x[i] / scale * gamma[i];
        }

        return new Vector(output);
    }
}
```

参数量非常少：

```java
RMSNorm norm = new RMSNorm(4096, 1e-6);
```

一共 4096 个可训练参数。作为对比，一个 4096 到 4096 的无偏置 `LinearLayer` 有 16,777,216 个——差了四千倍。

这里只实现了前向传播，还没把 `gamma` 接进第八课的 Autograd 和优化器。

### 15.8 LayerNorm 与 RMSNorm 的区别

LayerNorm 在算尺度之前，会先减去均值：

```java title="cs336/LayerNorm.java"
static Vector layerNorm(Vector input) {

    double mean = mean(input);

    Vector centered = input.subtract(mean);

    double scale = Math.sqrt(meanSquare(centered) + epsilon);

    return centered
            .divide(scale)
            .multiplyElementWise(gamma)
            .add(beta);
}
```

RMSNorm 没有减均值那一步：

```java title="cs336/RmsNorm.java"
static Vector rmsNorm(Vector input) {

    double scale = Math.sqrt(meanSquare(input) + epsilon);

    return input
            .divide(scale)
            .multiplyElementWise(gamma);
}
```

这个差别在输入整体平移时最明显：

| 输入 | LayerNorm | RMSNorm |
| --- | --- | --- |
| `[1, 2, 3]` | `[-1.2247, 0, 1.2247]` | `[0.4629, 0.9258, 1.3887]` |
| `[3, 4, 5]` | `[-1.2247, 0, 1.2247]` | `[0.7348, 0.9798, 1.2247]` |

（假设 `gamma` 全为 1、`beta` 全为 0、忽略 epsilon。）

每个元素都加了 2，LayerNorm 的输出一动不动——因为它先减了均值，共同偏移被彻底消掉。RMSNorm 的输出则整段变了：它只除以均方根，偏移被保留在分子里。

| 特性 | LayerNorm | RMSNorm |
| --- | --- | --- |
| 减去均值 | 是 | 否 |
| 控制数值尺度 | 是 | 是 |
| 保留向量方向（缩放前） | 不一定 | 是 |
| 可训练参数 | gamma、通常还有 beta | gamma |
| 计算开销 | 相对较高 | 相对较低 |

RMSNorm 的设计思想是：稳定数值尺度，并不一定需要同时把均值归零。

### 15.9 在 Transformer 中的实际行为

假设输入：

```java
HiddenStates input;

// Shape(batchSize, sequenceLength, hiddenDim)
// Shape(8, 1024, 512)
```

RMSNorm 沿最后一个轴执行：

```java
for (int b = 0; b < batchSize; b++) {
    for (int t = 0; t < sequenceLength; t++) {

        output[b][t] = rmsNorm.forward(input[b][t]);
    }
}
```

每个 Token 的隐藏向量独立归一化，但共享同一个 `gamma`。

不跨 Batch 算 RMS，也不跨 Token 算 RMS。

```java
// 输入
Shape.of(8, 1024, 512);

// 输出
Shape.of(8, 1024, 512);

// 可训练参数（整个模型只有一份）
Shape.of(512);
```

这也是「逐 Token」这个词的具体含义：`batch` 和 `sequence` 两个轴从来不参与统计。

### 15.10 下一个问题

RMSNorm 能控制尺度了，但每一层仍然可能覆盖前一层保存的信息：

```java
hidden = attention.forward(hidden);

hidden = mlp.forward(hidden);
```

赋值直接替换了原来的 HiddenState。

从软件架构看，为什么不让每层只负责产生一个增量？

```java
HiddenStates delta = attention.forward(hidden);

hidden = hidden.add(delta);
```

这会引出 Transformer 里另一种极重要的设计。

下一课：Residual Connection（残差连接）与 Residual Stream（残差流）。

我们会看到，现代 Transformer 更适合被理解成一个不断被读取、修改的共享状态，而不是一摞函数。
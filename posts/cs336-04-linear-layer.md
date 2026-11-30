---
title: 一千层线性层，等价于一层：用强类型 Java 重讲 CS336（四）
description: 从单个神经元推到矩阵乘法，算出 LinearLayer(512, 2048) 的一百万个参数，然后证明堆叠一千层线性变换仍然只是一个仿射变换——这就是必须有非线性的原因。
date: 2026-12-03
category: CS336
tags:
  - Java
  - CS336
  - 线性层
  - 矩阵乘法
---

上一课我们实现了 Embedding，可以把 `TokenId` 转换成 `Vector`。

现在的问题是：如何对向量做可学习的变换？

## 第四课：Linear Layer 线性层

### 4.1 从函数出发

假设存在这样一个接口：

```java title="cs336/Layer.java"
public interface Layer {

    Vector forward(Vector input);
}
```

它接收一个向量，返回另一个向量。

我们希望这个函数的行为不是由程序员写死，而是由一组可训练的参数决定。

先从最简单的情况开始：输入一个数字，输出一个数字。

```java title="cs336/Linear.java"
public class Linear {

    double weight;
    double bias;

    double forward(double input) {
        return input * weight + bias;
    }
}
```

其中：

- `weight`：权重，控制输入对输出的影响。
- `bias`：偏置，控制输出的整体平移。
- `forward()`：前向传播，即使用当前参数计算结果。

```stats title="一个单变量线性层" meta="weight = 1.2，bias = 0.0" note="改参数就是改函数，所谓训练就是在找这两个数。"
## 调用一次
weight | 1.2 | 输入的影响倍数
bias | 0.0 | 整体平移
forward(1.0) | 1.20 | 1.0 × 1.2 + 0.0
```

改变参数，就能改变函数行为。

严格来说，带有 bias 的变换在数学上叫仿射变换（Affine Transformation），但深度学习里通常还是叫 Linear Layer。这个用词不严谨是行业惯例，知道就行。

### 4.2 多个输入，一个输出

假设输入不再是一个数字，而是一个三维向量：

```java
Vector input = new Vector(new double[]{2.0, 3.0, 4.0});
```

我们希望每个输入维度对输出产生不同程度的影响，因此给每个维度分配一个权重：

```java
Vector weight = new Vector(new double[]{0.5, -1.0, 2.0});

double bias = 0.1;
```

那么：

```java
double output = Geometry.dot(input, weight) + bias;

// 2.0 *  0.5
// 3.0 * -1.0
// 4.0 *  2.0
// + 0.1
//
// = 6.1
```

这就是一个最简单的线性神经元。封装起来：

```java title="cs336/LinearNeuron.java"
public record LinearNeuron(Vector weight, double bias) {

    public double forward(Vector input) {
        return Geometry.dot(input, weight) + bias;
    }
}
```

类型签名为：

```text
Vector -> double
```

维度从 N 塌缩成了 1。注意 `dot` 自带维度检查，所以这里不需要再写一遍 if。

### 4.3 多个输入，多个输出

一个神经元只能输出一个数字。

如果希望输入三维向量、输出二维向量呢？

很简单，用两个神经元：

```java title="cs336/PairLayer.java"
LinearNeuron neuronA = /* ... */;
LinearNeuron neuronB = /* ... */;

Vector forward(Vector input) {
    return new Vector(new double[]{
        neuronA.forward(input),
        neuronB.forward(input)
    });
}
```

每个神经元拥有自己独立的权重。

但与其存一堆 `LinearNeuron` 对象，不如直接把所有权重排成一个二维数组：

```java
double[][] weights = {
    {0.5, -1.0, 2.0},
    {1.0,  0.5, 0.0}
};

double[] biases = {0.1, 0.2};
```

这个二维数组就是矩阵（Matrix）。

矩阵的每一行对应一个神经元的权重，所以「矩阵乘向量」实际上只是批量执行点积。

### 4.4 实现完整的 Linear Layer

现在可以实现一个通用线性层：

```java title="cs336/LinearLayer.java"
public final class LinearLayer implements Layer {

    private final int inputDim;
    private final int outputDim;

    private final double[][] weights;
    private final double[] biases;

    public LinearLayer(int inputDim, int outputDim) {
        this.inputDim = inputDim;
        this.outputDim = outputDim;

        this.weights = new double[outputDim][inputDim];
        this.biases = new double[outputDim];
    }

    @Override
    public Vector forward(Vector input) {

        if (input.dimension() != inputDim) {
            throw new IllegalArgumentException("Dimension mismatch");
        }

        double[] output = new double[outputDim];

        for (int i = 0; i < outputDim; i++) {
            double sum = biases[i];

            for (int j = 0; j < inputDim; j++) {
                sum += weights[i][j] * input.values()[j];
            }

            output[i] = sum;
        }

        return new Vector(output);
    }
}
```

于是任意维度的线性变换都能做了：

```java
LinearLayer layer = new LinearLayer(512, 2048);

Vector input = embedding.encode(token);
// Vector(512)

Vector output = layer.forward(input);
// Vector(2048)
```

这里的实现暂时没有参数初始化和训练接口，只定义了前向传播。

顺带说一句类型的价值：`inputDim` 和 `outputDim` 是 `LinearLayer` 自己记着的，`forward` 进来先比一次维度。要是用裸数组，`weights[i][j]` 越界只会给你一个 `ArrayIndexOutOfBoundsException`，不会告诉你「512 的层接到了 768 的输入上」。

### 4.5 参数量与计算量

对于：

```java
new LinearLayer(inputDim, outputDim);
```

参数量为：

```java
long parameters = (long) inputDim * outputDim + outputDim;
```

拿 `(512, 2048)` 算一遍：

```stats title="LinearLayer(512, 2048)" meta="参数量与前向计算" note="只算参数存储和前向乘加，不含梯度、优化器状态与中间激活值。"
## 规模
可训练参数 | 1,050,624 | 512 × 2048 + 2048
FP32 权重 | 4.01 MiB | 每参数 4 字节
BF16 权重 | 2.00 MiB | 每参数 2 字节
## 计算
单向量前向 FLOPs | 2,097,152 | 每个输出 512 次乘加
```

要看见规模的影响，得把几个真实的层尺寸摆在一起：

| 层 | 参数量 | FP32 权重 |
| --- | --- | --- |
| 512 → 2048 | 1,050,624 | 4.0 MiB |
| 2048 → 2048 | 4,196,352 | 16.0 MiB |
| 4096 → 4096 | 16,781,312 | 64.0 MiB |
| 8192 → 32768 | 268,468,224 | 1.0 GiB |
| 12288 → 49152 | 604,028,928 | 2.3 GiB |

最后一行就是 GPT-3 175B 的 FFN 尺寸：`d_model = 12288`，四倍扩张到 49152。单层六亿参数，96 层加起来是 58B——175B 里三分之一在这里，不在注意力上。

以后看到一个 7B 或 70B 模型，不必把它想象成什么神秘结构。它的大部分参数，就存成这样的权重矩阵。

### 4.6 一个隐藏的问题

既然我们已经能做线性变换，那能不能通过堆叠大量线性层，获得非常强大的神经网络？

```java
Vector forward(Vector input) {
    Vector x = layer1.forward(input);
    x = layer2.forward(x);
    x = layer3.forward(x);

    return x;
}
```

答案是：不能仅凭这种堆叠增加表达能力。

先用单变量情况证明：

```java
double layer1(double x) {
    return 2 * x + 3;
}

double layer2(double x) {
    return 4 * x + 5;
}
```

把两层组合起来：

```java
double forward(double x) {
    return layer2(layer1(x));
}
```

展开：

```java
return 4 * (2 * x + 3) + 5;
```

化简：

```java
return 8 * x + 17;
```

```sketch title="两个仿射变换的复合还是一个仿射变换" note="链式法则在这里什么都不做：常数层只是互相乘、互相加。"
<svg viewBox="0 0 704 140">
  <rect class="panel" x="0" y="0" width="704" height="140" rx="10"/>
  <text class="caps" x="24" y="30">COMPOSE</text>
  <g class="node plain"><rect x="24" y="52" width="150" height="44" rx="4"/><text class="mid" x="99" y="79">×2 + 3</text></g>
  <path class="edge" d="M178 74 H214" marker-end="url(#arrow)"/>
  <g class="node plain"><rect x="218" y="52" width="150" height="44" rx="4"/><text class="mid" x="293" y="79">×4 + 5</text></g>
  <path class="edge" d="M372 74 H406" marker-end="url(#arrow)"/>
  <text class="small" x="420" y="79">≡</text>
  <g class="node orange"><rect x="452" y="52" width="180" height="44" rx="4"/><text class="mid" x="542" y="79">×8 + 17</text></g>
  <text class="small" x="452" y="120">一层就能写完，多出来的层一个参数都没增加。</text>
</svg>
```

两层可以被完全等价地压缩为一层。矩阵情况下也有同样的性质——只是把 `×2` 换成矩阵 `A`、`+3` 换成向量 `b`，两个仿射变换的复合仍然是 `A₂A₁x + (A₂b₁ + b₂)`，还是仿射。

即使堆叠一千层纯线性变换，整个网络仍然等价于一个仿射变换。

所以，我们必须在层与层之间引入一种不能被简单合并的函数。

那就是下一课：Activation Function（激活函数）与非线性表达能力。
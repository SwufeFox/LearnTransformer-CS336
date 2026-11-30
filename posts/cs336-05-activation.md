---
title: 一条直线画不出 V 形：用强类型 Java 重讲 CS336（五）
description: ReLU 只有一行，但它让网络第一次拥有了线性变换达不到的表达能力。用两个 ReLU 拼出绝对值函数，再把 Layer 接口升级成 MLP，最后看一眼现代 LLM 为什么用 SiLU。
date: 2026-12-04
category: CS336
tags:
  - Java
  - CS336
  - 激活函数
  - 神经网络
---

上一课我们证明了：无论堆叠多少线性层，整个网络仍然等价于单个仿射变换。

单纯增加层数，并不会让模型学到更复杂的函数。

我们需要引入非线性。

## 第五课：Activation Function 激活函数

### 5.1 最简单的非线性函数

先定义激活函数的接口：

```java title="cs336/ActivationFunction.java"
@FunctionalInterface
public interface ActivationFunction {

    double apply(double input);
}
```

`@FunctionalInterface` 在这里不是装饰：它保证这个接口只有一个抽象方法，于是 `new ActivationFunction() { ... }` 和 `x -> Math.max(0, x)` 是同一个东西。

最简单、也最经典的激活函数之一，是 ReLU（Rectified Linear Unit）：

```java title="cs336/ReLU.java"
public final class ReLU implements ActivationFunction {

    @Override
    public double apply(double input) {
        return Math.max(0.0, input);
    }
}
```

行为非常简单：负数归零，正数保持不变。

```java
ReLU relu = new ReLU();

relu.apply(-3.0); // 0.0
relu.apply(-1.0); // 0.0
relu.apply( 0.0); // 0.0
relu.apply( 1.0); // 1.0
relu.apply( 3.0); // 3.0
```

它在原点折了一下——就是这一折，让 ReLU 不再是一个全局线性函数。

这个看起来几乎没有技术含量的函数，却从根本上改变了神经网络的表达能力。

### 5.2 为什么非线性能够增加表达能力？

假设我们希望神经网络实现绝对值函数：

```java
double target(double x) {
    return Math.abs(x);
}
```

显然，无论怎么调下面的参数：

```java
double forward(double x) {
    return weight * x + bias;
}
```

都不可能在整个实数范围内正确表达它。因为一条直线画不出 V 形。

但如果引入两个 ReLU 神经元：

```java
double forward(double x) {

    double a = relu.apply(x);
    double b = relu.apply(-x);

    return a + b;
}
```

我们就能精确实现绝对值函数：

```stats title="x = −2.0 时两个 ReLU 的分工" meta="ReLU(x) + ReLU(−x) = |x|" note="两个神经元都不聪明，加起来正好是 V 形。"
## 神经元
A：ReLU(x) | 0.0 | 负数被截断
B：ReLU(−x) | 2.0 | 把负的那半翻正
## 输出
求和 | 2.0 | = |−2.0|
```

注意这里发生了什么。

我们没有直接编写绝对值函数，而是通过多个简单函数的组合，构造出了一个更复杂的函数。

神经网络的基本思想正是如此：用大量可训练的简单变换加非线性，逼近复杂的目标函数。注意关键词是「可训练」——上面那两个 ReLU 的权重是写死的，真实网络里它们是学出来的。

### 5.3 从标量激活函数到向量激活层

之前定义的激活函数只能接受一个 `double`。

而线性层返回的是 `Vector`。

因此需要一个适配层，把激活函数应用到向量的每个元素：

```java title="cs336/ActivationLayer.java"
public final class ActivationLayer implements Layer {

    private final ActivationFunction function;

    public ActivationLayer(ActivationFunction function) {
        this.function = function;
    }

    @Override
    public Vector forward(Vector input) {

        double[] output = new double[input.dimension()];

        for (int i = 0; i < input.dimension(); i++) {
            output[i] = function.apply(input.values()[i]);
        }

        return new Vector(output);
    }
}
```

例如：

```java
Layer activation = new ActivationLayer(new ReLU());

Vector input = new Vector(new double[]{-2.0, 3.0, -1.0, 4.0});

Vector output = activation.forward(input);
// Vector(0.0, 3.0, 0.0, 4.0)
```

这种操作叫 Element-wise Operation（逐元素运算）。

它不改变维度，也不在元素之间交换信息——和上一课的 `LinearLayer` 正好相反：线性层混维度，激活层只动数值。所以两者都不能省。

### 5.4 MLP：多层感知机

现在可以构建一个最基本的神经网络：MLP（Multi-Layer Perceptron）。

```java title="cs336/MLP.java"
public final class MLP implements Layer {

    private final LinearLayer up;
    private final ActivationLayer activation;
    private final LinearLayer down;

    public MLP(int inputDim, int hiddenDim) {
        this.up = new LinearLayer(inputDim, hiddenDim);
        this.activation = new ActivationLayer(new ReLU());
        this.down = new LinearLayer(hiddenDim, inputDim);
    }

    @Override
    public Vector forward(Vector input) {
        Vector hidden = up.forward(input);
        Vector activated = activation.forward(hidden);

        return down.forward(activated);
    }
}
```

```sketch title="MLP 的数据流" note="FFN 就是这一层结构：先扩宽，激活，再压回原维度。"
<svg viewBox="0 0 704 160">
  <rect class="panel" x="0" y="0" width="704" height="160" rx="10"/>
  <text class="caps" x="24" y="30">UP · NONLINEAR · DOWN</text>
  <g class="node plain"><rect x="24" y="56" width="100" height="40" rx="4"/><text class="mid" x="74" y="81">Vector(512)</text></g>
  <path class="edge" d="M128 76 H156" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="160" y="56" width="140" height="40" rx="4"/><text class="mid" x="230" y="81">up · 512→2048</text></g>
  <path class="edge" d="M304 76 H332" marker-end="url(#arrow)"/>
  <g class="node teal"><rect x="336" y="56" width="74" height="40" rx="4"/><text class="mid" x="373" y="81">ReLU</text></g>
  <path class="edge" d="M414 76 H442" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="446" y="56" width="150" height="40" rx="4"/><text class="mid" x="521" y="81">down · 2048→512</text></g>
  <path class="edge" d="M600 76 H628" marker-end="url(#arrow)"/>
  <text class="small" x="632" y="81">Vector(512)</text>
  <text class="small" x="24" y="130">中间那层更宽：网络有地方同时摆下更多特征，再压回原来的表示空间。</text>
</svg>
```

假设输入维度为 512、隐藏维度为 2048：

```java
MLP mlp = new MLP(512, 2048);

Vector input = embedding.encode(token);
// Vector(512)

Vector output = mlp.forward(input);
// Vector(512)
```

为什么先升维再降维？

因为更宽的中间层允许网络同时构造更多特征，再把这些特征组合回原来的表示空间。参数量也已经算过了——`up` 和 `down` 各一百万个，中间那层是最贵的地方。

这个结构已经非常接近 Transformer 中的 FFN（Feed-Forward Network）。

### 5.5 现代语言模型使用的激活函数

ReLU 很简单，但现代 LLM 经常用 SiLU：

```java title="cs336/SiLU.java"
public final class SiLU implements ActivationFunction {

    @Override
    public double apply(double x) {

        double sigmoid = 1.0 / (1.0 + Math.exp(-x));

        return x * sigmoid;
    }
}
```

它不直接截断所有负数，而是平滑地调节输入：$x \cdot \sigma(x)$。

```echarts title="ReLU 与 SiLU" note="x = −1 时 ReLU 给 0，SiLU 给 −0.2689；ReLU 在原点有折角，SiLU 处处平滑。" height="320"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 52, "right": 28, "top": 36, "bottom": 36},
  "legend": {"top": 8, "right": 24},
  "xAxis": {"type": "value", "min": -4, "max": 4, "name": "x"},
  "yAxis": {"type": "value", "min": -1, "max": 4, "name": "f(x)"},
  "series": [
    {"name": "ReLU", "type": "line", "showSymbol": false, "data": [[-4.0, 0.0], [-3.5, 0.0], [-3.0, 0.0], [-2.5, 0.0], [-2.0, 0.0], [-1.5, 0.0], [-1.0, 0.0], [-0.5, 0.0], [0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [1.5, 1.5], [2.0, 2.0], [2.5, 2.5], [3.0, 3.0], [3.5, 3.5], [4.0, 4.0]]},
    {"name": "SiLU", "type": "line", "smooth": true, "showSymbol": false, "data": [[-4.0, -0.0719], [-3.5, -0.1026], [-3.0, -0.1423], [-2.5, -0.1896], [-2.0, -0.2384], [-1.5, -0.2736], [-1.0, -0.2689], [-0.5, -0.1888], [0.0, 0.0], [0.5, 0.3112], [1.0, 0.7311], [1.5, 1.2264], [2.0, 1.7616], [2.5, 2.3104], [3.0, 2.8577], [3.5, 3.3974], [4.0, 3.9281]]}
  ]
}
```

SiLU 平滑、处处可微；ReLU 在零点不可微，负数区域的梯度恒为零。

这两点差别听起来很小，实际影响不小：梯度恒为零意味着这个神经元一旦把输入全推到负数侧，就再也收不到任何信号——所谓「神经元死亡」。SiLU 在负半轴留了一条很浅的坡，让这种死法不那么绝对。

至于为什么可微性和梯度这么重要，我们还没有正式讨论。

补一句现实里的位置：Llama 系列用的 SwiGLU，门控那一支就是 SiLU。

## 现在手上有哪些类型

```java
public interface LanguageModel {
    ProbabilityDistribution predict(TokenSequence context);
}

public interface Embedding {
    Vector encode(TokenId token);
    int dimension();
}

public interface Layer {
    Vector forward(Vector input);
}

@FunctionalInterface
public interface ActivationFunction {
    double apply(double input);
}
```

我们已经拥有 `Embedding`、`LinearLayer`、`ActivationLayer` 和 `MLP`。

不过这些组件目前都只能前向传播，还完全不会学习——代码里没有参数初始化，也没有梯度管理。

下一课进入 Loss Function（损失函数）：如何严格定义一个模型预测得有多糟糕，并把「预测错误」转换成一个可用于优化的数值。
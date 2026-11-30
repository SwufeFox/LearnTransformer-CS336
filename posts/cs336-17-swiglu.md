---
title: FFN 拿走了三分之二的参数：用强类型 Java 重讲 CS336（十七）
description: GLU 把「生成特征」和「控制特征」拆成两块权重，SwiGLU 只把 Sigmoid 换成 SiLU。三个矩阵多花 50% 参数，所以要缩宽；缩完之后 FFN 仍然占掉 Block 里 66.8% 的参数。
date: 2026-12-16
category: CS336
tags:
  - Java
  - CS336
  - SwiGLU
  - FFN
---

上一课我们组装出了完整的 `TransformerBlock`。

但其中的 MLP 仍是第五课那个传统结构。今天研究现代 LLM 为什么用三个权重矩阵，而不是两个。

## 第十七课：SwiGLU 与门控前馈网络

### 17.1 传统 FFN 的局限

回顾第五课的 MLP：

```java
Vector forward(Vector input) {

    Vector hidden = Wup.forward(input);

    hidden = silu.forward(hidden);

    return Wdown.forward(hidden);
}
```

它包含两个可训练的 `LinearLayer`：

```java
LinearLayer Wup;   // 512 -> 2048
LinearLayer Wdown; // 2048 -> 512
```

其中 `Wup` 负责从输入构造特征，`SiLU` 负责非线性，`Wdown` 负责把特征重新组合回 Residual Stream。

但特征的生成与激活仍然耦合在同一个矩阵上：`Wup` 算出来的东西，只能整体地被激活函数处理一遍。

能不能把这两项职责拆开？

### 17.2 Gate：门控

先脱离神经网络，定义一个简单的门控函数：

```java
double gate(double value, double coefficient) {

    return value * coefficient;
}
```

例如：

```java
gate(10.0, 0.0); // 0.0
gate(10.0, 0.5); // 5.0
gate(10.0, 1.0); // 10.0
gate(10.0, 2.0); // 20.0
```

`value` 表示实际信息，`coefficient` 表示如何调节这份信息。

用类型把两者分开：

```java title="cs336/FeatureGate.java"
public record Feature(double value) {
}

public record Gate(double coefficient) {
}

static Feature apply(Feature feature, Gate gate) {

    return new Feature(feature.value() * gate.coefficient());
}
```

这个 Gate 可以抑制、保留、放大，甚至反转 Feature（系数为负时）。

真正重要的是：Gate 本身也可以由输入动态生成。

（这两个是标量教学版；17.7 里的 `Features` / `Gates` 是同一语义的向量版，形状不同而已。）

### 17.3 从固定权重到动态门控

假设模型需要提取某种特征。

普通 `LinearLayer`：

```java
double feature = dot(input, weight);
```

`weight` 是训练完就固定的参数。

现在给它配一个独立的投影：

```java
double feature = featureProjection.forward(input);

double gate = gateProjection.forward(input);

double output = feature * gate;
```

不同的输入不仅产生不同的 Feature，还产生不同的 Gate。模型于是能按当前输入动态调节特征的强度。

一个人为构造的例子：

| 输入语境 | Feature | Gate | 输出 |
| --- | --- | --- | --- |
| 有关金融的文本 | 8.0 | 1.0 | 8.0 |
| 有关生物的文本 | 8.0 | 0.1 | 0.8 |
| 无关文本 | 8.0 | 0.0 | 0.0 |

这里的语义分工只是帮助理解，并不是实际模型中预先定义好的特征。

### 17.4 乘法为什么有价值？

考虑两个输入维度：

```java
public record Input(double x, double y) {
}
```

一个无偏置线性神经元只能执行：

```java
double forward(Input input) {
    return w1 * input.x() + w2 * input.y();
}
```

如果目标函数是：

```java
double target(Input input) {
    return input.x() * input.y();
}
```

单个线性神经元无法在整个输入空间内表达它——它对 `x` 的导数恒为 `w1`，而目标函数的导数是 `y`。

但门控结构可以直接构造这种乘法交互：

```java
double forward(Input input) {

    double feature = input.x();

    double gate = input.y();

    return feature * gate;
}
```

这叫 Multiplicative Interaction（乘性交互）：一个特征的作用强度取决于另一个特征。

普通带激活的 MLP 也能近似这种关系，但门控结构是直接提供乘法机制，不必靠拟合。

### 17.5 GLU：Gated Linear Unit

最初的 GLU 用 Sigmoid 生成门控系数：

```java
double sigmoid(double x) {
    return 1.0 / (1.0 + Math.exp(-x));
}
```

然后执行：

```java
Vector forward(Vector input) {

    Vector feature = Wup.forward(input);

    Vector gate = sigmoid.forward(Wgate.forward(input));

    return feature.multiplyElementWise(gate);
}
```

Sigmoid 的输出始终落在 0 和 1 之间，可以当作控制信息通过程度的阀门。

注意这里已经是两块权重、两个投影：`Wup` 产内容，`Wgate` 产开关。

### 17.6 SwiGLU

SwiGLU 把 GLU 里的 Sigmoid 换成 SiLU：

```java
double silu(double x) {
    return x * sigmoid(x);
}
```

于是核心实现变成：

```java
Vector feature = Wup.forward(input);

Vector gate = silu.forward(Wgate.forward(input));

Vector output = feature.multiplyElementWise(gate);
```

再通过 `Wdown` 恢复原始维度。

```stats title="Feature 4.0，Gate 投影 1.0" meta="SiLU(1) = 0.7311" note="这一组参数下，门控衰减了特征。"
## 中间量
Feature | 4.0000 | Wup 的输出
Gate 投影 | 1.0000 | Wgate 的输出
SiLU(gate) | 0.7311 | 1.0 × σ(1.0)
## 结果
Feature × SiLU(gate) | 2.9242 | 4.0 × 0.7311
```

关键在于 SiLU 不像 Sigmoid 那样把 Gate 限制在 0 到 1 之间。

SiLU 在负半轴会给出负值（上一课算过，x = −1 时是 −0.2689），在正半轴可以超过 1。所以 SwiGLU 的 Gate 不是概率，而是一个输入相关的连续调节系数——它可以放大，也可以翻转符号。

### 17.7 完整 Java 实现

```java title="cs336/SwiGLU.java"
public record Features(Vector value) {
}

public record Gates(Vector coefficients) {
}

public final class SwiGLU implements Layer {

    private final LinearLayer up;
    private final LinearLayer gate;
    private final LinearLayer down;

    private final ActivationLayer silu = new ActivationLayer(new SiLU());

    public SwiGLU(int hiddenDim, int intermediateDim) {

        this.up = new LinearLayer(hiddenDim, intermediateDim);
        this.gate = new LinearLayer(hiddenDim, intermediateDim);
        this.down = new LinearLayer(intermediateDim, hiddenDim);
    }

    @Override
    public Vector forward(Vector input) {

        Features features = new Features(up.forward(input));

        Gates gates = new Gates(silu.forward(gate.forward(input)));

        Vector activated = features.value()
                .multiplyElementWise(gates.coefficients());

        return down.forward(activated);
    }
}
```

整个 SwiGLU 只有三个可训练投影和一个固定激活函数。

没有 Router，没有条件分支，也没有离散选择。所有运算都是连续的，可以直接走第八课那套自动微分。

### 17.8 为什么 SwiGLU 的中间维度通常更小？

传统 FFN 有两个矩阵，SwiGLU 有三个（忽略 Bias）：

```java
long traditionalParameters(int hiddenDim, int intermediateDim) {
    return 2L * hiddenDim * intermediateDim;
}

long swigluParameters(int hiddenDim, int intermediateDim) {
    return 3L * hiddenDim * intermediateDim;
}
```

直接替换架构、保持中间维度不变，参数量就多 50%。

为了公平分配参数预算，通常要缩小 SwiGLU 的中间维度：

```java
int traditionalDim = 4 * hiddenDim;

int swigluDim = traditionalDim * 2 / 3;

// 等价于 8 * hiddenDim / 3
```

拿 `hiddenDim = 4096` 算一遍（缩宽后向上对齐到 64 的倍数）：

```data title="hiddenDim = 4096 时的三种配置" bars="参数量" note="对齐到 64 是工程惯例，不是数学要求；真实模型常用别的粒度。"
架构 | 中间维度 | 参数量
传统 FFN | 16,384 | 134,217,728
等宽 SwiGLU | 16,384 | 201,326,592
缩宽 SwiGLU | 10,944 | 134,479,872
```

`8 × 4096 / 3 = 10922.67`，向上对齐到 64 的倍数是 10944。

于是参数预算和传统 FFN 基本持平（134.48M 对 134.22M，差 0.2%），换来的是一种不同的非线性结构。

### 17.9 Transformer 的参数究竟分布在哪里？

假设一个标准 Dense TransformerBlock：

```java
int hiddenDim = 4096;
int intermediateDim = 11008;
```

Attention 四个矩阵：

```java
long attentionParams = 4L * hiddenDim * hiddenDim;

// 67_108_864
```

SwiGLU 三个矩阵：

```java
long ffnParams = 3L * hiddenDim * intermediateDim;

// 135_266_304
```

两组 RMSNorm：

```java
long normParams = 2L * hiddenDim;

// 8_192
```

```echarts title="单个 TransformerBlock 的参数分布" note="标准 MHA、无 Bias 的示例，不含 Embedding 与 LM Head。总计 202,383,360，约 2.02 亿。" height="320"
{
  "tooltip": {"trigger": "item", "formatter": "{b}：{c}（{d}%）"},
  "legend": {"bottom": 4, "left": "center"},
  "series": [
    {
      "type": "pie",
      "radius": ["40%", "64%"],
      "center": ["50%", "46%"],
      "data": [
        {"name": "SwiGLU FFN", "value": 135266304},
        {"name": "Attention", "value": 67108864},
        {"name": "RMSNorm", "value": 8192}
      ]
    }
  ]
}
```

一个值得注意的事实：Attention 是 Transformer 最著名的组件，但在这类 Dense 模型里，FFN 占掉了 Block 内约三分之二的参数。

这也解释了后来 MoE 的设计选择——研究人员主要把 FFN 换成多个 Expert，而不是把整个 `TransformerBlock` 专家化。要扩谁，先看参数在谁身上。

### 17.10 更新 TransformerBlock

现在可以换掉传统 MLP 了：

```java title="cs336/TransformerBlock.java"
public final class TransformerBlock {

    private final RMSNorm attentionNorm;
    private final RMSNorm ffnNorm;

    private final MultiHeadAttention attention;
    private final SwiGLU ffn;

    public HiddenStates forward(HiddenStates x) {

        x = x.add(
                attention.forward(
                        attentionNorm.forward(x)));

        x = x.add(
                ffn.forward(
                        ffnNorm.forward(x)));

        return x;
    }
}
```

这里假设 `SwiGLU` 已经扩展到支持批量 `Tensor`，并采用无偏置线性投影。前面那些 Java 是向量级教学实现，还不是完整可训练的工程。

下一课：LM Head 与 Weight Tying（权重共享）。

要解决 Transformer 最后一个结构性问题：怎么把 4096 维的连续表示，重新变成整个词表上的概率分布。做完那一课，组装一个完整现代 Dense LLM 的零件就齐了。
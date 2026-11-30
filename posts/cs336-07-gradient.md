---
title: 导数是斜率，梯度是方向：用强类型 Java 重讲 CS336（七）
description: 把训练问题写成一个函数优化问题，然后用数值微分量出「参数动一点，Loss 变多少」。−36 这个数是什么意思，为什么往反方向走，以及为什么这套办法在十亿参数上直接崩掉。
date: 2026-12-06
category: CS336
tags:
  - Java
  - CS336
  - 梯度下降
  - 导数
---

上一课我们定义了 Loss，能判断模型预测得有多糟糕。

现在要解决训练的核心问题：怎么根据 Loss 改参数？

先从只有一个参数的模型开始，不急着引入反向传播。

## 第七课：Derivative 与 Gradient

### 7.1 将 Loss 视为参数的函数

假设有一个极其简单的模型：

```java title="cs336/Model.java"
public final class Model {

    double weight = 2.0;

    double forward(double input) {
        return input * weight;
    }
}
```

训练样本：

```java title="cs336/ScalarExample.java"
public record ScalarExample(double input, double target) {
}

ScalarExample example = new ScalarExample(3.0, 12.0);
```

（上一课的 `TrainingExample` 是 Token 版的；这里是标量练习，换成另一个 record，免得同一个名字有两种形状。）

我们希望输入 3 时，模型输出 12。

当前模型的行为是：

```java
double prediction = model.forward(3.0);
// 6.0
```

为了方便推导，这里暂时不用交叉熵，改用平方误差（Squared Error）：

```java
double loss(double prediction, double target) {
    double error = prediction - target;
    return error * error;
}
```

把模型和损失函数组合：

```java title="cs336/Objective.java"
double objective(double weight) {

    double prediction = 3.0 * weight;

    return loss(prediction, 12.0);
}
```

注意这个类型签名：

```text
double objective(double weight);
```

整个训练问题已经被转换成一个函数优化问题。

```stats title="w = 2.0 时的一次评估" meta="objective(2.0)" note="训练就是在这条曲线上找最低点。"
## 当前位置
参数 weight | 2.00 | 唯一的自由度
模型预测 | 6.00 | 3.0 × 2.0
Loss | 36.0000 | 离 12.0 差 6.0，平方
```

但是，对于拥有数十亿参数的模型，我们根本无法绘制完整的 Loss 曲面。

我们只能拿到当前位置的局部信息。

### 7.2 数值微分

假设当前参数是：

```java
double weight = 2.0;
```

稍微增大它，观察 Loss 的变化：

```java
double epsilon = 0.0001;

double oldLoss = objective(weight);
double newLoss = objective(weight + epsilon);
```

计算结果：

```java
oldLoss = 36.0;
newLoss = 35.99640009;
```

然后算 Loss 的变化量与参数变化量的比值：

```java
double slope = (newLoss - oldLoss) / epsilon;

// -35.9991
```

这个结果非常重要。它告诉我们，在当前参数附近：

- 增大 weight 会使 Loss 下降。
- 减小 weight 会使 Loss 上升。
- 参数每增加一个极小单位，Loss 的变化速率约为 −36。

把这个操作抽象成接口：

```java title="cs336/ScalarFunction.java"
@FunctionalInterface
public interface ScalarFunction {

    double apply(double input);
}
```

实现数值微分：

```java title="cs336/Derivative.java"
static double derivative(ScalarFunction function, double input) {

    double epsilon = 1e-5;

    return (function.apply(input + epsilon)
            - function.apply(input)) / epsilon;
}
```

当 epsilon 趋近于零时，这个变化率在可微点趋近于真正的导数（Derivative）。

这个写法本身有个代价：为了得到一个数，要算两次前向。第 7.6 节会来找它算账。

### 7.3 导数的几何意义

导数就是函数在某个位置的局部斜率。

```echarts title="Loss 曲线与 w = 2.5 处的切线" note="切线斜率 −27：往右走一步，Loss 就少 27 步的量。改参数就是沿着这条线滑下去。" height="320"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 52, "right": 28, "top": 40, "bottom": 40},
  "legend": {"top": 8, "right": 24},
  "xAxis": {"type": "value", "min": 2, "max": 6, "name": "weight"},
  "yAxis": {"type": "value", "min": 0, "max": 40, "name": "loss"},
  "series": [
    {"name": "loss = (3w − 12)²", "type": "line", "smooth": true, "showSymbol": false, "data": [[2.0, 36.0], [2.25, 27.5625], [2.5, 20.25], [2.75, 14.0625], [3.0, 9.0], [3.25, 5.0625], [3.5, 2.25], [3.75, 0.5625], [4.0, 0.0], [4.25, 0.5625], [4.5, 2.25], [4.75, 5.0625], [5.0, 9.0], [5.25, 14.0625], [5.5, 20.25], [5.75, 27.5625], [6.0, 36.0]]},
    {"name": "切线（斜率 −27）", "type": "line", "showSymbol": false, "data": [[2.2, 28.35], [2.9, 9.45]]}
  ]
}
```

观察三个特殊位置：

| weight | Loss | 导数 |
| --- | --- | --- |
| 2.0 | 36 | −36 |
| 4.0 | 0 | 0 |
| 6.0 | 36 | +36 |

导数的符号告诉我们局部变化方向，绝对值告诉我们函数对参数变化的敏感程度。

最低点处导数为零——这就是「这里是平的」的数学说法。

### 7.4 Gradient Descent 梯度下降

既然导数指向函数值增大的局部方向，那就反方向移动：

```java
double gradient = derivative(this::objective, weight);

weight = weight - learningRate * gradient;
```

`learningRate` 是学习率，控制每一次移动的幅度。

假设：

```java
double weight = 2.0;
double gradient = -36.0;
double learningRate = 0.05;

weight -= learningRate * gradient;

// weight = 3.8
```

再做一次前向传播：

```java
objective(2.0); // 36.0
objective(3.8); // 0.36
```

Loss 下降了。

继续重复这个过程，模型就能逐渐逼近最优参数：

```data title="learningRate = 0.03 的前六步" bars="Loss" mark="0" note="每步都对当前参数重新求一次导数。Loss 塌得很快，因为这个问题只是一个二次函数。"
Step | Weight | Loss
0 | 2.0000 | 36.00000
1 | 3.0800 | 7.61760
2 | 3.5768 | 1.61188
3 | 3.8053 | 0.34107
4 | 3.9105 | 0.07217
5 | 3.9588 | 0.01527
```

参数逐渐向最优点（w = 4）收敛。

试着把学习率调大。

你会发现，即使知道正确的移动方向，也可能因为步子迈得太大，导致 Loss 不断增大——甚至来回震荡。这就是训练发散（Divergence）的一种来源。

### 7.5 从 Derivative 扩展到 Gradient

现实中的模型显然不只有一个参数。

假设现在有三个：

```java title="cs336/Parameters.java"
public record Parameters(double w1, double w2, double bias) {
}
```

Loss 函数的类型也变了：

```java title="cs336/ObjectiveFunction.java"
public interface ObjectiveFunction {

    double evaluate(Parameters parameters);
}
```

此时需要分别计算每个参数对 Loss 的影响：

```java title="cs336/Gradient.java"
public record Gradient(double dW1, double dW2, double dBias) {
}
```

每次固定其他参数、只观察其中一个参数的变化，这叫偏导数（Partial Derivative）。

把全部偏导数组合在一起，就得到梯度（Gradient）。

对于通用神经网络，把 `Parameters` 换成 `Vector`，接口形状不变：

```java title="cs336/Differentiator.java"
public interface ObjectiveFunction {

    double evaluate(Vector parameters);
}

public interface Differentiator {

    Vector gradient(ObjectiveFunction objective, Vector parameters);
}
```

输入一个 N 维参数向量，返回一个 N 维梯度向量。它们的维度必须完全相同——这也是第三课给 `Vector` 挂上 `dimension()` 的用处。

优化过程就变成：

```java title="cs336/Sgd.java"
static Vector step(Vector parameters, Vector gradients, double learningRate) {

    double[] next = new double[parameters.dimension()];

    for (int i = 0; i < parameters.dimension(); i++) {
        next[i] = parameters.values()[i]
                - learningRate * gradients.values()[i];
    }

    return new Vector(next);
}
```

这里特意没有原地改 `parameters.values()[i]`。第三课说过 `Vector` 是不可变的，直接在数组上做减法就把那条约定破了——先算出新数组、再构造新 `Vector`，代价是每步一次拷贝，换来的是「同一个 `Vector` 永远表示同一组参数」。

这就是最基础的梯度下降优化器。

### 7.6 为什么我们仍然无法训练大模型？

刚才的数值微分，需要对每个参数分别试探：

```java
for (int i = 0; i < parameterCount; i++) {

    gradients[i] = numericalDerivative(
            objective,
            parameters,
            i);
}
```

假设一个模型有 1B 参数，那么算一次完整梯度就要约十亿次额外前向传播——按 7.2 那个实现，每次试探还要算两次。

完全不可行。

我们需要一种算法，通过一次前向加一次反向，算出所有参数的梯度。

这就是 Backpropagation（反向传播）。

不过在学反向传播之前，必须先理解一个更基础的机制：怎么计算复合函数的导数。

下一课：Chain Rule（链式法则）与 Computational Graph（计算图）。我们会亲手实现一个极简版的自动微分引擎，逐步接近 PyTorch Autograd 的底层原理。
---
title: 梯度大，不代表该跳得远：用强类型 Java 重讲 CS336（二十）
description: 从 SGD 到 Momentum 再到 AdamW：为什么要记住历史梯度、为什么二阶矩要开根号、为什么权重衰减必须解耦。最后算一笔账——一个 1B 模型训练要 14.9 GiB，是权重本身的八倍。
date: 2026-12-19
category: CS336
tags:
  - Java
  - CS336
  - AdamW
  - 优化器
---

上一课我们完成了完整的训练步骤：

```java
BatchLogits logits = model.forward(batch.input());

Loss loss = crossEntropy.forward(logits, batch.target());

loss.backward();

optimizer.step();

optimizer.zeroGrad();
```

其中 `backward()` 计算梯度，`optimizer.step()` 决定怎么用梯度。

计算梯度与使用梯度，是两个独立的问题。

## 第二十课：Optimizer 优化器

### 20.1 定义优化器接口

先看可训练参数。第十八课只声明了读的两个方法，这里补上写入口：

```java title="cs336/Parameter.java"
public interface Parameter {

    Tensor value();

    Tensor gradient();

    void assign(Tensor newValue);

    void zeroGrad();
}
```

`value` 和 `gradient` 必须拥有相同的 Shape。

再定义优化器：

```java title="cs336/Optimizer.java"
public interface Optimizer {

    void step();

    void zeroGrad();
}
```

优化器持有模型的可训练参数：

```java
List<Parameter> parameters = model.parameters();

Optimizer optimizer = new AdamW(parameters, config);
```

它不需要知道模型是 Transformer、CNN 还是 MLP。

只要模型能提供参数及其梯度，优化器就能工作。

### 20.2 SGD：随机梯度下降

最简单的优化器：

```java title="cs336/SGD.java"
public final class SGD implements Optimizer {

    private final List<Parameter> parameters;
    private final double learningRate;

    @Override
    public void step() {

        for (Parameter p : parameters) {

            Tensor delta = p.gradient().multiply(learningRate);

            p.assign(p.value().subtract(delta));
        }
    }

    @Override
    public void zeroGrad() {
        parameters.forEach(Parameter::zeroGrad);
    }
}
```

核心只有一条规则：

```java
parameter -= learningRate * gradient;
```

`S` 代表 Stochastic（随机），因为我们用小批量数据估计梯度，而不是每次遍历整个训练集。

所以每个 Batch 产生的梯度都可能带噪声。

### 20.3 梯度为什么存在噪声？

假设某个参数为：

```java
double weight = 2.0;
```

六个 Batch 对它的梯度可能是：

```java
double[] gradients = {-3.0, -2.0, 1.0, -4.0, 2.0, -3.0};
```

总体偏向负数，但中间有明显反向的梯度。

直接执行 SGD，参数会反复朝不同方向移动，原地打转。

我们希望优化器别过度依赖当前 Batch，而是参考过去的梯度。

### 20.4 Momentum：动量

给每个参数增加一个状态：

```java title="cs336/MomentumState.java"
public final class MomentumState {

    Tensor velocity;
}
```

`velocity` 与参数同 Shape。每次更新时把历史与当前混合：

```java
double beta = 0.9;

velocity = velocity.multiply(beta)
        .add(gradient.multiply(1.0 - beta));

parameter = parameter.subtract(velocity.multiply(learningRate));
```

手算两步：

```java
double velocity = 0.0;
double gradient = -3.0;

velocity = 0.9 * velocity + 0.1 * gradient;
// -0.3
```

下一轮梯度变成正数：

```java
gradient = 1.0;

velocity = 0.9 * velocity + 0.1 * gradient;
// -0.17
```

当前梯度已经转正，动量仍然是负的——优化器不会立即掉头。

把 20.3 那六个梯度全部喂进去看：

```echarts title="同一个参数，两条轨迹" note="beta = 0.9。梯度在 −4 和 +2 之间来回跳，速度项被抹平成一串负值。" height="320"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 52, "right": 28, "top": 40, "bottom": 40},
  "legend": {"top": 8, "right": 24},
  "xAxis": {"type": "category", "name": "batch", "data": ["1", "2", "3", "4", "5", "6"]},
  "yAxis": {"type": "value", "name": "数值", "min": -4.5, "max": 2.5},
  "series": [
    {"name": "梯度", "type": "line", "data": [-3.0, -2.0, 1.0, -4.0, 2.0, -3.0]},
    {"name": "velocity", "type": "line", "smooth": true, "data": [-0.3, -0.47, -0.323, -0.6907, -0.4216, -0.6795]}
  ]
}
```

beta 越大，历史信息保留越多，对新变化的响应也越慢。

现在优化器不再是无状态函数，而是一个拥有历史状态的计算系统。

### 20.5 不同参数是否应该用相同的学习率？

考虑两个参数：

```java
double gradientA = 100.0;
double gradientB = 0.001;

double learningRate = 0.01;
```

直接执行 SGD：

```java
double updateA = learningRate * gradientA;
// 1.0

double updateB = learningRate * gradientB;
// 0.00001
```

更新幅度相差十万倍。

但梯度大，并不必然意味着应该做这么大的更新。它也可能只是因为该参数处在不同的数值尺度上。

我们希望为每个参数建立自适应的更新尺度。

### 20.6 Second Moment：二阶矩

Momentum 记录梯度的移动平均。现在再记录一个：梯度平方的移动平均。

```java title="cs336/AdamState.java"
public final class AdamState {

    Tensor firstMoment;

    Tensor secondMoment;

    long step;
}
```

更新规则：

```java
firstMoment = firstMoment.multiply(beta1)
        .add(gradient.multiply(1.0 - beta1));

secondMoment = secondMoment.multiply(beta2)
        .add(gradient.square().multiply(1.0 - beta2));
```

| 状态 | 记录内容 | 用途 |
| --- | --- | --- |
| firstMoment | 梯度的移动平均 | 估计更新方向 |
| secondMoment | 梯度平方的移动平均 | 估计梯度尺度 |

二阶矩不是方差，也不是二阶导数，它只是梯度平方的统计量。

然后用它来调整更新幅度：

```java
Tensor direction = firstMoment.divide(
        secondMoment.sqrt().add(epsilon));
```

直观地说：

- 某个参数长期梯度很大，就相应缩小更新尺度。
- 某个参数长期梯度很小，就相应放大其有效更新尺度。

开根号这一步是关键：它把「平方」的量纲拉回到梯度本身，所以分子分母可以直接相比。

### 20.7 Bias Correction：偏差修正

刚才的实现有个问题。两个 Moment 都初始化为零：

```java
double m = 0.0;
double v = 0.0;
```

假设第一轮梯度为 10：

```java
double beta1 = 0.9;
double beta2 = 0.999;

double gradient = 10.0;

m = beta1 * m + (1.0 - beta1) * gradient;
// 1.0

v = beta2 * v + (1.0 - beta2) * gradient * gradient;
// 0.1
```

历史为零，早期统计自然偏向零。Adam 用下面的修正：

```java
double correctedM = m / (1.0 - Math.pow(beta1, step));
double correctedV = v / (1.0 - Math.pow(beta2, step));
```

当 `step = 1`：

```java
correctedM; // 10.0
correctedV; // 100.0
```

一步就把 1.0 和 0.1 还原成 10 和 100。随着步数增加，修正系数逐渐趋近 1。

完整的更新规则：

```java
double update = learningRate * correctedM
        / (Math.sqrt(correctedV) + epsilon);

parameter -= update;
```

Adam 是 Adaptive Moment Estimation 的缩写。

### 20.8 AdamW：解耦权重衰减

现代 LLM 预训练常用 AdamW，`W` 是 Weight Decay。

先理解权重衰减本身：

```java
parameter *= 1.0 - learningRate * weightDecay;
```

每次更新，参数向零轻微收缩。AdamW 把这件事与梯度的自适应调整分开：

```java
double oldValue = parameter;

double adamUpdate = learningRate * correctedM
        / (Math.sqrt(correctedV) + epsilon);

double decayUpdate = learningRate * weightDecay * oldValue;

parameter = oldValue - adamUpdate - decayUpdate;
```

为什么不干脆把惩罚塞进梯度？

```java
gradient += weightDecay * parameter;
```

因为那样这个惩罚也会经过 Moment 统计和自适应缩放——梯度越大的参数，被衰减得反而越少。

AdamW 要的是衰减独立于这些操作。这就是 Decoupled Weight Decay。

### 20.9 实现 AdamW

```java title="cs336/AdamWConfig.java"
public record AdamWConfig(
        double learningRate,
        double beta1,
        double beta2,
        double epsilon,
        double weightDecay) {
}
```

```java title="cs336/AdamWState.java"
public final class AdamWState {

    Tensor m;
    Tensor v;
    long step;
}
```

核心更新方法：

```java title="cs336/AdamW.java"
void update(Parameter parameter, AdamWState state, AdamWConfig config) {

    Tensor weight = parameter.value();
    Tensor grad = parameter.gradient();

    double b1 = config.beta1();
    double b2 = config.beta2();
    double lr = config.learningRate();

    state.step++;

    // 一阶矩
    state.m = state.m.multiply(b1)
            .add(grad.multiply(1.0 - b1));

    // 二阶矩
    state.v = state.v.multiply(b2)
            .add(grad.square().multiply(1.0 - b2));

    // 偏差修正
    Tensor mHat = state.m.divide(1.0 - Math.pow(b1, state.step));
    Tensor vHat = state.v.divide(1.0 - Math.pow(b2, state.step));

    // 自适应参数更新
    Tensor delta = mHat.divide(vHat.sqrt().add(config.epsilon()))
            .multiply(lr);

    // 独立权重衰减
    Tensor decayed = weight.multiply(1.0 - lr * config.weightDecay());

    parameter.assign(decayed.subtract(delta));
}
```

这里用教学版 Tensor API，省略了状态初始化、参数分组、原地更新和混合精度处理。

实际训练经常对 Bias 和 Normalization 参数设置不同的 Weight Decay——这类参数分组在工程代码里比算法本身更容易写错。

### 20.10 为什么训练如此消耗显存？

假设 BF16 权重、BF16 梯度、FP32 主权重、FP32 AdamW 状态。每个参数需要：

| 数据 | 类型 | 字节数 |
| --- | --- | --- |
| 模型权重 | BF16 | 2 |
| 梯度 | BF16 | 2 |
| 高精度主权重 | FP32 | 4 |
| First Moment | FP32 | 4 |
| Second Moment | FP32 | 4 |
| 合计 | | 16 |

```stats title="1B 参数的 AdamW 状态" meta="混合精度：BF16 权重与梯度，FP32 主权重与矩" note="不含 Activation、Attention 中间结果和临时缓冲区。不同实现的实际开销不同。"
## 只存权重
BF16 权重 | 1.863 GiB | 2 字节 × 1e9
## 全参数训练
梯度 | 1.863 GiB | 与权重同尺寸
FP32 主权重 | 3.725 GiB | 优化器更新的对象
First Moment | 3.725 GiB | 一阶矩
Second Moment | 3.725 GiB | 二阶矩
合计 | +14.90 GiB | 每参数 16 字节
```

一个 1B 模型，光存 BF16 权重只要 1.86 GiB；按上面的方案做全参数训练，参数加训练状态就要 14.9 GiB。

八倍。而真正跑起来还要更多——第十九课算过，单是 8192 个 Token 的 Logits 就是 500 MiB。

这也是后来出现 8-bit Optimizer、LoRA、ZeRO、Optimizer Offloading 的原因。它们从不同角度削同一笔账。

### 20.11 当前知识体系

现在可以严格区分训练系统里的三个职责：

```java title="cs336/TrainingSystem.java"
public interface Model {

    BatchLogits forward(TokenIdTensor input);
}

public interface Autograd {

    void backward(Loss loss);
}

public interface Optimizer {

    void step();

    void zeroGrad();
}
```

Model 定义计算结构，Autograd 算梯度，Optimizer 决定怎么更新。

但还有一个问题没解决：

```java
double learningRate = 0.0003;
```

为什么是 `0.0003`？为什么不能从训练开始到结束都用同一个学习率？

下一课：Learning Rate Schedule、Warmup、Cosine Decay 与 Gradient Clipping。

那才是「模型练炸了」这句话真正指向的地方。
---
title: 为什么偏偏是对数：用强类型 Java 重讲 CS336（六）
description: 先用「1 减去正确答案的概率」当损失，看它在哪里失灵；再从最大似然一步步推出负对数似然——对数不是审美选择，是等价变换。最后算一下逐个参数暴力试探要多少天。
date: 2026-12-05
category: CS336
tags:
  - Java
  - CS336
  - 损失函数
  - 交叉熵
---

我们已经能用 `LinearLayer` 和 `ActivationLayer` 构建足够复杂的函数。

但怎么让模型自己找到合适的参数？

先解决一个前置问题：怎么用一个数值衡量预测质量。

## 第六课：Loss Function 损失函数

### 6.1 定义训练样本

回到最初的语言模型接口：

```java title="cs336/LanguageModel.java"
public interface LanguageModel {
    ProbabilityDistribution predict(TokenSequence context);
}
```

训练时，我们不仅要提供输入，还要提供正确答案：

```java title="cs336/TrainingExample.java"
public record TrainingExample(TokenSequence context, TokenId target) {
}
```

例如：

```java
TrainingExample example = new TrainingExample(
        tokenize("我喜欢吃"),
        tokenId("苹果"));
```

我们假设这里的「苹果」恰好对应一个 Token。

模型的预测结果可能是：

| Token | 预测概率 |
| --- | --- |
| 苹果 | 0.6 |
| 香蕉 | 0.3 |
| 鱼 | 0.1 |

现在需要一个函数，对这个预测结果进行评价：

```java title="cs336/LossFunction.java"
public interface LossFunction {

    double compute(ProbabilityDistribution prediction, TokenId target);
}
```

规定：Loss 越小，预测质量越好。

### 6.2 设计第一种损失函数

最直观的设计方式：

```java title="cs336/SimpleLoss.java"
public final class SimpleLoss implements LossFunction {

    @Override
    public double compute(
            ProbabilityDistribution prediction,
            TokenId target) {
        return 1.0 - prediction.probabilityOf(target);
    }
}
```

正确答案的概率越高，Loss 越低。

看起来完全合理。把几个典型概率摊开看：

```data title="同一个预测，两种损失的不同态度" bars="NLL = −ln p" mark="1e-8" note="SimpleLoss 永远不超过 1，NLL 没有上界——这就是它们最根本的区别。"
正确答案概率 p | SimpleLoss = 1−p | NLL = −ln p
0.9 | 0.1000 | 0.1054
0.5 | 0.5000 | 0.6931
0.3 | 0.7000 | 1.2040
0.01 | 0.9900 | 4.6052
1e-8 | 1.0000 | 18.4207
```

`SimpleLoss` 有两个问题：它不能充分区分极低概率的错误，而且并不等价于最大化整个训练语料的似然。

例如正确答案是「苹果」：

- 模型 A 给出 1% 的概率。
- 模型 B 给出 0.000001% 的概率。

两者的预测质量天差地别，但 `SimpleLoss` 分别是 0.99 和 0.99999999——**几乎相同**。

我们希望对极端错误施加更大的惩罚。

### 6.3 Negative Log-Likelihood

引入自然对数函数：

```java
Math.log(double x);
```

定义域是正实数，底数是自然常数 $e$。

把损失函数改成：

```java title="cs336/NegativeLogLikelihood.java"
public final class NegativeLogLikelihood implements LossFunction {

    @Override
    public double compute(
            ProbabilityDistribution prediction,
            TokenId target) {
        double p = prediction.probabilityOf(target);

        return -Math.log(p);
    }
}
```

这就是负对数似然（NLL）。

它有两个重要的边界性质：

```java
-Math.log(1.0); //  0.0
-Math.log(0.0); // Infinity
```

完全正确的预测，损失为零；认为正确答案绝对不可能出现的预测，损失为无穷大。

但是，为什么偏偏是对数？为什么不是平方、立方或者随便什么单调函数？

### 6.4 从最大似然推导 NLL

假设训练数据由三个连续 Token 组成：

```java
TokenSequence sequence = tokenize("我 喜欢 狐狸");
```

模型分别进行预测：

```java
double p1 = model.predict(emptyContext).probabilityOf(tokenId("我"));
double p2 = model.predict(tokenize("我")).probabilityOf(tokenId("喜欢"));
double p3 = model.predict(tokenize("我 喜欢")).probabilityOf(tokenId("狐狸"));
```

根据概率的链式法则，模型生成整个序列的概率是：

```java
double likelihood = p1 * p2 * p3;
```

假设：

```java
double p1 = 0.5;
double p2 = 0.8;
double p3 = 0.6;

double likelihood = p1 * p2 * p3;
// 0.24
```

我们希望调整模型参数，让这个值尽可能大。这就是 Maximum Likelihood Estimation（最大似然估计）。

然而，如果训练序列有一百万个 Token 呢？

```java
double likelihood = 1.0;

for (double p : probabilities) {
    likelihood *= p;
}
```

大量小于 1 的浮点数不断相乘，最终会数值下溢：

```java
Math.pow(0.5, 10000);
// 0.0
```

不是说概率真的等于零，而是 `double` 已经无法表示这么微小的数。

于是用对数的性质把连乘拆成连加：

```java
double logLikelihood = 0.0;

for (double p : probabilities) {
    logLikelihood += Math.log(p);
}
```

```mermaid title="从最大似然到 NLL，四步等价变换" note="每一步都不改变最优解的位置，改变的只是数值上好不好算。"
flowchart TD
  A["最大化 P(序列) = p₁·p₂·…·pₙ"] --> B["取对数：log 严格单调，最优点不动"]
  B --> C["连乘变连加：Σ log pᵢ"]
  C --> D["取负号：最大化改成最小化"]
  D --> E["NLL = −Σ log pᵢ"]
```

对数是严格单调递增函数，所以最大化 `logLikelihood` 与最大化 `likelihood` 有相同的最优解。最后取负号，把最大化变成最小化：

```java
double loss = -logLikelihood;
```

所以 NLL 不是谁随手设计的惩罚函数，而是最大似然估计经过等价变换之后的优化目标。换成平方，最优解就变了——这才是不选平方的真正原因，不是「看起来不够专业」。

### 6.5 Cross Entropy 交叉熵

之前我们假设正确答案只有一个 Token。但更一般的情况下，正确答案也可以是一个概率分布：

```java title="cs336/DistributionLoss.java"
public interface DistributionLoss {

    double compute(
            ProbabilityDistribution prediction,
            ProbabilityDistribution target);
}
```

例如，教师模型认为下一个 Token 有多种合理的可能：

| Token | 目标分布 q | 学生模型预测 p |
| --- | --- | --- |
| 苹果 | 0.7 | 0.6 |
| 香蕉 | 0.2 | 0.3 |
| 鱼 | 0.1 | 0.1 |

交叉熵的实现：

```java title="cs336/CrossEntropy.java"
public final class CrossEntropy implements DistributionLoss {

    private final List<TokenId> vocabulary;

    @Override
    public double compute(
            ProbabilityDistribution prediction,
            ProbabilityDistribution target) {
        double loss = 0.0;

        for (TokenId token : vocabulary) {

            double q = target.probabilityOf(token);
            double p = prediction.probabilityOf(token);

            if (q == 0.0) {
                continue;
            }

            loss -= q * Math.log(p);
        }

        return loss;
    }
}
```

如果正确答案只有「苹果」，目标分布就是：

```java
苹果 -> 1.0
香蕉 -> 0.0
鱼   -> 0.0
```

这种分布被称为 One-hot Distribution。

此时交叉熵自然退化为 NLL：

```java
loss = -1.0 * Math.log(appleProbability);
```

这也是为什么语言模型预训练里，Cross Entropy 和 NLL 经常被近似当成同一个概念——在 one-hot 目标下它们确实是同一个式子。

当目标是软概率分布时，交叉熵还能用来做模型蒸馏（Knowledge Distillation）。

### 6.6 整个数据集的训练损失

可以进一步实现数据集级别的损失计算：

```java title="cs336/Dataset.java"
public record Dataset(List<TrainingExample> examples) {

    public Dataset {
        examples = List.copyOf(examples);
    }
}
```

```java title="cs336/Evaluation.java"
static double evaluate(
        LanguageModel model,
        Dataset dataset,
        LossFunction lossFunction) {

    double totalLoss = 0.0;

    for (TrainingExample example : dataset.examples()) {

        ProbabilityDistribution prediction =
                model.predict(example.context());

        totalLoss += lossFunction.compute(
                prediction,
                example.target());
    }

    return totalLoss / dataset.examples().size();
}
```

这里算的是平均 Token Loss，前提是每个样本预测一个 Token。

现在终于可以定量判断训练效果了：

```echarts title="训练损失与验证损失" note="示意曲线，不是本课跑出来的数据。验证集后期回升是过拟合的典型形状。" height="320"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 52, "right": 28, "top": 40, "bottom": 40},
  "legend": {"top": 8, "right": 24},
  "xAxis": {"type": "category", "name": "step", "data": ["0", "500", "1000", "1500", "2000", "2500", "3000", "3500", "4000", "4500", "5000"]},
  "yAxis": {"type": "value", "name": "loss", "min": 2, "max": 10},
  "series": [
    {"name": "train", "type": "line", "smooth": true, "showSymbol": false, "data": [9.2, 7.4, 6.1, 5.2, 4.5, 4.0, 3.7, 3.45, 3.28, 3.17, 3.10]},
    {"name": "val", "type": "line", "smooth": true, "showSymbol": false, "data": [9.2, 7.5, 6.3, 5.4, 4.75, 4.25, 3.9, 3.68, 3.55, 3.52, 3.58]}
  ]
}
```

真实训练里通常不会先算概率再取对数，而是直接拿模型输出的 Logits，用数值更稳定的 LogSoftmax + CrossEntropy 实现。这里保留概率接口，是为了先看清优化目标本身。

### 6.7 下一个问题

现在我们已经可以执行：

```java
double loss = evaluate(model, dataset, lossFunction);
```

但假设模型有一亿个参数：

```java
float[] parameters = new float[100_000_000];
```

当前 Loss 是 `5.73`。

我们究竟应该改哪个参数？往大改还是往小改？改多少？

一种极其暴力的办法是逐个尝试：

```java
double oldLoss = evaluate(model, dataset, lossFunction);

parameters[0] += 0.0001f;

double newLoss = evaluate(model, dataset, lossFunction);

boolean improved = newLoss < oldLoss;
```

```stats title="逐个试探要多久" meta="一亿个参数" note="假设单次完整前向 5 ms，还只是为了决定一个参数该往哪边挪。"
## 单次评估
参数量 | 100,000,000 | float，权重 400 MB
逐个试探 | 5.8 天 | 1e8 × 5 ms
## 内存
权重 + 梯度 + Adam 状态 | 1.6 GB | 四份 float
```

成本显然无法接受。

下一课：Derivative、Gradient 与 Gradient Descent（导数、梯度与梯度下降）。我们从这种暴力试探出发，推导怎么计算「参数动一点，Loss 会怎么变」，然后再进自动微分与反向传播。
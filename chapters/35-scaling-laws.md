---
title: '模型越大，未必是同一笔预算下最好的模型'
subtitle: 'Scaling Laws 与 Chinchilla'
description: '从可分离的幂律 Loss 模型出发，推导固定计算预算下参数量与数据量的最优分配，并理解推理成本如何改写这个答案。'
---

上一章给出了算力预算的基本等式 `C ≈ 6ND`。

接下来的核心问题是：给定不同的参数量 `N` 和训练 Token 数 `D`，模型最终能收敛到怎样的验证集损失？

先建立一个清醒的认知：**Scaling Laws（缩放定律）不是像牛顿定律那样的物理法则，而是科学家通过大量对照实验总结出来的经验规律。**

## 35.1 定义经验模型

经典的 Chinchilla 式幂律经验模型把最终验证损失写成三项之和，用 Java `record` 表示就是：

```java title="cs336/ScalingLaw.java"
public record ScalingLaw(
        double irreducibleLoss,
        double a,
        double b,
        double alpha,
        double beta) {

    double predict(long parameters, long tokens) {
        if (parameters <= 0 || tokens <= 0) {
            throw new IllegalArgumentException();
        }

        return irreducibleLoss
                + a * Math.pow(parameters, -alpha)
                + b * Math.pow(tokens, -beta);
    }
}
```

对应的数学形式为 `L(N, D) = E + A / N^α + B / D^β`，每一项各自承担不同的含义：

- `E`（`irreducibleLoss`）：该拟合形式下的渐近下界，即使参数和数据无限大也消不掉的那部分损失。
- `A / N^α`：模型容量不足带来的损失项。
- `B / D^β`：训练数据不足带来的损失项。

需要明确，这只是经验参数化公式，并不保证现实世界的语言建模损失真的能严丝合缝地拆成两个完全独立的来源。

当 `A`、`B`、`α`、`β` 为正时，增大参数或增大数据都会让损失下降，但边际收益会越来越小。尤其要注意，这些拟合系数严重依赖具体的语料分布、tokenizer、模型架构与训练配方——**绝对不能把不同实验体系拟合出来的系数和单位混在一起套用**。

## 35.2 为什么固定计算量下会出现最优点？

现在把上一章的算力约束塞进去。令 `computeProduct = C / 6`，于是 `D = computeProduct / N`，代回预测函数：

```java
double lossAtBudget(double n, double c, ScalingLaw law) {
    double d = c / (6 * n);

    return law.irreducibleLoss()
            + law.a() * Math.pow(n, -law.alpha())
            + law.b() * Math.pow(d, -law.beta());
}
```

一眼就能看出矛盾所在：在总算力 `C` 锁死的前提下，随着模型规模 `N` 变大，参数项 `A / N^α` 确实在变小；但与此同时，分摊给它的训练数据 `D` 不得不按反比例缩水，导致数据项 `B / D^β` 急剧膨胀。

两头拉扯之下，只要模型假设与可行区间成立，固定预算下的损失曲线通常就会在中间某处出现一个唯一的极小值。

## 35.3 推导最优 N 与 D

为了找出这个极小值，我们以 `u = log(N)` 作为优化变量。由于 `D = C / (6N)`，`log(D)` 会随着 `u` 增加而等量减小。根据链式法则，Loss 对 `u` 的导数可以写成：

```java
double derivativeByLogN(double n, double d, ScalingLaw law) {
    return -law.alpha() * law.a() * Math.pow(n, -law.alpha())
            + law.beta() * law.b() * Math.pow(d, -law.beta());
}
```

令导数为零，得到最优平衡条件：`alpha * modelTerm == beta * dataTerm`。注意一个常见误解：最优点并不是「让参数损失项和数据损失项相等」，只有当 `α = β` 时这两项才刚好相等。

把这个条件解出来，就能直接算出给定预算 `c` 下的理论最优分配：

```java title="cs336/ComputeOptimal.java"
public record OptimalAllocation(double parameters, double tokens) {
}

static OptimalAllocation optimize(double c, ScalingLaw law) {
    double logProduct = Math.log(c / 6.0);
    double logRatio = Math.log(law.alpha() * law.a())
            - Math.log(law.beta() * law.b());

    double logN = (logRatio + law.beta() * logProduct)
            / (law.alpha() + law.beta());

    double n = Math.exp(logN);
    double d = Math.exp(logProduct - logN);
    return new OptimalAllocation(n, d);
}
```

需要提醒，这是在连续 `N`、`D`、正系数以及严格固定 `6ND` 预算下得到的解析解。真实的 Transformer 参数量只能落在离散的架构配置上，还受限于单卡/集群显存和手头可用的独立数据总量，因此工程上还必须在解析最优点附近的几个可行离散配置里重新比较一轮。

## 35.4 为什么 Chinchilla 常被说成 N 与 D 同比例增长？

顺着上面的解析解继续看：最优 `N` 随总算力 `C` 增长的指数是 `β / (α + β)`，而最优 `D` 随 `C` 增长的指数是 `α / (α + β)`。

如果拟合出来的 `α` 与 `β` 彼此接近，那么两个指数就都接近 `1 / 2`。这意味着**计算预算扩大到 4 倍时，理论上应该把模型参数量和训练数据量近似各扩大到 2 倍**。

Chinchilla 论文当年正是通过这条规律发现：在其研究的模型家族、语料和训练配方下，此前很多大模型其实处于「模型太大、数据太少」的欠训练状态，进而提出了更均衡的资源分配策略。大家常听到的「每个参数配约 20 个 Token」，本质上是该研究配置下的经验量级，而**不是所有模型、语料和部署目标都必须死守的普适常数**。

```data title="假设 α=β 且常数不变的规模变化" bars="N 相对规模"
C 相对预算 | N 相对规模 | D 相对规模
1 | 1 | 1
4 | 2 | 2
16 | 4 | 4
64 | 8 | 8
```

## 35.5 一个完整的手算例子

为了让单位保持干净，令 `n = N / 1M`、`d = D / 1M`。假设某个虚构模型满足经验公式 `L = 1 + 2 / sqrt(n) + 4 / sqrt(d)`，而我们的总预算锁定在 `n * d = 10000`（再次强调：这是为了方便口算的虚构教学系数，并非 Chinchilla 实测参数）。

这里 `α = β = 0.5`，因此一阶最优化条件退化成两项相等：`2 / sqrt(n) = 4 / sqrt(d)`。两边平方化简得到 `d = 4n`，代回预算约束 `n * d = 10000`，立刻解得 `n = 50`（50M 参数）、`d = 200`（200M Token）。

把周围几档离散配比全算出来对比一下：

```data title="固定 n*d=10000 的假设损失" bars="Loss"
n 百万 | d 百万 | Loss
25 | 400 | 1.6000
50 | 200 | 1.5657
100 | 100 | 1.6000
200 | 50 | 1.7071
```

可以看到，最小模型（25M）和最大模型（200M）都不是最优；在这个人为构造的例子里，连续最优点恰好落在 `50M` 参数配 `200M` Token 上。

## 35.6 推理成本会改变最优答案

如果目标只是「用最少的预训练 FLOPs 压低验证损失」，Chinchilla 最优解确实是好答案。但如果模型训练完之后还要上线服务海量请求，账本就完全变了——**训练得更久的小模型，虽然在预训练阶段多花了一点算力，却能在漫长的推理生命周期里把单 Token 服务成本大幅打下来**。

```java
record LifecycleCost(
        double trainingCost,
        double inferenceCostPerToken,
        long lifetimeGeneratedTokens) {

    double total() {
        return trainingCost + inferenceCostPerToken * lifetimeGeneratedTokens;
    }
}
```

因此，生产级模型的「最优规模」从来不是单纯最小化预训练算力 `C`，而是训练损失、服务质量、推理延迟与全生命周期总成本的联合权衡。

相关经典研究可参考 [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) 与 [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)。

下一章：既然别人的拟合常数不能直接照搬，那我们怎样只花很小的算力预算，自己做一组实验把曲线画出来？

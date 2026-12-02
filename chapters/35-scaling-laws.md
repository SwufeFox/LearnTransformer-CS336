---
title: '模型越大，未必是同一笔预算下最好的模型'
subtitle: 'Scaling Laws 与 Chinchilla'
description: '从可分离的幂律 Loss 模型出发，推导固定计算量下的 N/D 最优分配。'
---

上一章给出了 C≈6ND。现在要预测不同 N 和 D 的模型最终可以达到怎样的验证损失。Scaling Laws 不是物理定律，而是通过实验发现的经验规律。

## 35.1 定义经验模型

```java title="cs336/ScalingLaw.java"
public record ScalingLaw(double irreducibleLoss,double a,double b,
                         double alpha,double beta) {
    double predict(long parameters,long tokens) {
        if (parameters <= 0 || tokens <= 0)
            throw new IllegalArgumentException();
        return irreducibleLoss
            + a*Math.pow(parameters,-alpha)
            + b*Math.pow(tokens,-beta);
    }
}
```

形式为 L(N,D)=E+A/N^α+B/D^β。E 是该拟合形式中的渐近项；A/N^α 表示模型规模不足带来的损失项，B/D^β 表示数据不足的损失项。这是经验参数化，并不能保证真实世界存在两个严格独立的损失来源。

A、B、α、β 为正时，两个项都随资源增加而下降，且边际收益逐渐减小。参数值依数据、tokenizer、架构和训练配方变化。不能混用来自不同实验的系数与单位。

## 35.2 为什么固定计算量下会出现最优点？

令 computeProduct = C/6，则 D = computeProduct/N。将其代回预测函数：

```java
 double lossAtBudget(double n,double c,ScalingLaw law) {
    double d = c/(6*n);
    return law.irreducibleLoss()
        + law.a()*Math.pow(n,-law.alpha())
        + law.b()*Math.pow(d,-law.beta());
 }
```

随着 N 增大，第一项变小，但 D 下降，第二项变大。因此固定计算量下的损失曲线通常有一个内部最小值（在模型假设与可行区间成立时）。

## 35.3 推导最优 N 与 D

用 log(N) 作为优化变量 u。D=c/(6N)，因此 log(D) 随 u 增加而减小。根据链式法则，Loss 对 u 的导数为：

```java
double derivativeByLogN(double n,double d,ScalingLaw law) {
    return -law.alpha()*law.a()*Math.pow(n,-law.alpha())
        + law.beta()*law.b()*Math.pow(d,-law.beta());
}
```

令导数为零，得 `alpha * modelTerm == beta * dataTerm`。注意不是一定要两个损失项相等，只有 α=β 时才相等。

```java title="cs336/ComputeOptimal.java"
public record OptimalAllocation(double parameters,double tokens) {}

static OptimalAllocation optimize(double c,ScalingLaw law) {
    double logProduct = Math.log(c/6.0);
    double logRatio = Math.log(law.alpha()*law.a())
                    - Math.log(law.beta()*law.b());
    double logN = (logRatio + law.beta()*logProduct)
                 / (law.alpha()+law.beta());
    double n = Math.exp(logN);
    double d = Math.exp(logProduct-logN);
    return new OptimalAllocation(n,d);
}
```

这是在连续 N、D、正系数、精确固定 6ND 预算下的解析解。真实模型参数只能选离散架构，还受到显存和可用数据约束，需要在邻近可行点重新比较。

## 35.4 为什么 Chinchilla 常被说成 N 与 D 同比例增长？

上式推导出 N 随 C 的增长指数为 β/(α+β)，D 的指数为 α/(α+β)。如果 α 与 β 接近，则两个指数都接近 1/2：计算预算扩大四倍，可以近似将模型和训练数据都扩大两倍。

Chinchilla 的研究发现，在其所研究的模型、语料及训练配方中，不少大模型训练得不够充分，并提出更均衡的模型与数据分配。常见的约 20 Token/参数是该研究配置下的经验量级，不是每个模型、数据和部署目标都必须遵守的常数。

```data title="假设 α=β 且常数不变的规模变化" bars="N 相对规模"
C 相对预算 | N 相对规模 | D 相对规模
1 | 1 | 1
4 | 2 | 2
16 | 4 | 4
64 | 8 | 8
```

## 35.5 一个完整的手算例子

为了使单位清楚，令 n=N/1M，d=D/1M，假设 L=1+2/sqrt(n)+4/sqrt(d)，n*d=10000。这是虚构教学系数，不是 Chinchilla 实测。

当 α=β=0.5 时，两项平衡要求 2/sqrt(n)=4/sqrt(d)，所以 d=4n，代入预算得 n=50，d=200。

```data title="固定 n*d=10000 的假设损失" bars="Loss"
n 百万 | d 百万 | Loss
25 | 400 | 1.6000
50 | 200 | 1.5657
100 | 100 | 1.6000
200 | 50 | 1.7071
```

最小模型和最大模型都不是最优，50M 参数、200M Token 是这个人为例子的连续最优点。

## 35.6 推理成本会改变最优答案

如果只优化预训练 FLOPs，较大的模型可能是合适的。但部署需要服务大量请求，小模型训练更多数据，可能在质量相近的条件下降低每 Token 推理费用。

```java
record LifecycleCost(double trainingCost,double inferenceCostPerToken,
                     long lifetimeGeneratedTokens) {
    double total() {
        return trainingCost + inferenceCostPerToken*lifetimeGeneratedTokens;
    }
}
```

部署最优是训练损失、服务质量、延迟与生命周期成本的联合问题，而不是只最小化预训练的 C。

参考 [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) 与 [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)。下一章：怎样花小预算真正拟合这些参数，而不是复制论文常数。

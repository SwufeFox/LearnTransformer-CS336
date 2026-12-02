---
title: '答案不唯一，那就学习什么样的答案更好'
subtitle: 'Reward Model、RLHF 与 Policy Gradient'
description: '从成对偏好推导奖励模型，再通过 log-prob 梯度理解自回归策略优化及 KL 约束。'
---

SFT 需要一个明确写死的目标回答。

但面对开放问题，合理答案往往不止一个，人类也很难替每一条 prompt 都写出「唯一最优」的文本。好在人类判断「A 比 B 更好」要容易得多——于是我们可以先收集成对偏好，训练一个评分函数，再用强化学习沿着评分方向优化生成策略。

## 46.1 偏好数据的强类型结构

先把成对偏好写成不可混淆的数据类型：

```java title="cs336/PreferencePair.java"
record Prompt(TokenSequence tokens) {
}

record Completion(TokenSequence tokens) {
}

record PreferencePair(Prompt prompt, Completion chosen, Completion rejected) {
}
```

`chosen` 与 `rejected` 必须对应同一个 `prompt`。这些偏好数据可以来自人类排序、经验证的自动评分，或明确的任务规则。

工程上必须同步记录标注协议与数据来源：一条回答被标为 `chosen`，只代表它在当时的标注规则下更受偏好，并不等于它在客观上「绝对正确」。

## 46.2 Reward Model：返回一个标量

有了偏好对，下一步是训练一个奖励模型（Reward Model），给任意 `(prompt, completion)` 打出一个标量分数：

```java title="cs336/RewardModel.java"
interface RewardModel {

    double score(Prompt prompt, Completion completion);
}
```

一种经典实现是把 `prompt` 与 `completion` 拼在一起送入 Transformer，取出最后一个有效位置的隐藏向量，再经过一个标量线性头输出 `reward`：

```java
HiddenState last = backbone.forward(join(prompt, completion)).lastValid();
double reward = scalarHead.forward(last.vector()).values()[0];
```

使用这个分数时，先记住两个边界：

- `reward` 不是概率，也不要求落在 `[0, 1]` 区间内；它只在相对比较和后续优化目标的定义下才有意义。
- Reward Model 的训练与评估，同样要严格对齐聊天模板、padding 规则和有效结束位置。

## 46.3 从概率模型推导 Preference Loss

怎么用成对比较去训练这个标量输出？Bradley–Terry 模型给出了一个简洁的概率假设：在给定 `prompt` 时，`chosen` 胜过 `rejected` 的概率等于 `sigmoid(rChosen - rRejected)`。

对这条概率取负对数似然，就得到偏好损失：

```java title="cs336/PreferenceLoss.java"
static double softplus(double x) {
    return Math.max(x, 0.0) + Math.log1p(Math.exp(-Math.abs(x)));
}

static double pairLoss(double chosen, double rejected) {
    return softplus(rejected - chosen);
}
```

把几组分数差代进去看一眼数值变化：

```data title="奖励差值与偏好损失"
chosen-rejected | Loss
-2 | 2.1269
0 | 0.6931
2 | 0.1269
5 | 0.0067
```

从公式和数值里能看出两个关键性质：

- 损失只取决于两者的差值 `chosen - rejected`。把所有 `reward` 同时加上同一个常数，不会改变任何偏好预测——这意味着 `reward` 的绝对零点并没有被偏好数据唯一固定。
- 上面的 `double` 版本用于验证数值直觉；真实训练时，要用可微 `Tensor` 或 `Scalar` 运算把梯度传回网络参数。

## 46.4 强化学习的对象是策略

拿到了固定的评分器，接下来就要让语言模型根据评分调整自己。在强化学习的语言里，我们要优化的对象是策略（Policy）：

```java title="cs336/Policy.java"
interface Policy {

    ProbabilityDistribution next(Prompt prompt, Completion prefix);

    double logProbability(Prompt prompt, Completion completion);
}

record Rollout(
        Prompt prompt,
        Completion completion,
        double reward,
        List<Double> behaviorLogProbs) {
}
```

把这套类型与强化学习术语一一对应起来：

- **State**：`prompt` 与已经生成的前缀 `prefix`。
- **Action**：模型选出的下一个 Token。
- **Trajectory**：完整生成出来的 `completion`。
- **Reward**：评分器对最终轨迹给出的分数（部分场景也会引入过程奖励）。

整个 RLHF 可以看成一条两阶段的反馈循环：

```mermaid title="RLHF 的两阶段反馈循环"
flowchart LR
  A["偏好数据"] --> B["训练 Reward Model"]
  B --> C["固定的评分器"]
  D["当前 Policy"] --> E["采样 Completion"]
  E --> C --> F["Reward"]
  F --> G["策略更新"] --> D
```

这里和 SFT 有一个本质差别：SFT 的训练文本是静态数据集，而 RLHF 的训练样本由当前或近期策略现场生成，数据分布会随着策略更新不断漂移。因此 `Rollout` 必须记下采样时所用的 policy 版本，以及每一步 action 对应的 `behaviorLogProbs`。

## 46.5 为什么 Reward 不能直接 backward？

假设模型采样出了两个离散 Token，Reward Model 给它打分 `5`。就算 Reward Model 本身也是一个可微神经网络，我们也不能直接对着 `5` 调用 `backward()` 来更新语言模型——因为中间隔着 `sample()`，它吐出的是离散 Token ID，普通链式法则穿不过离散采样操作。

绕开这个障碍的办法，是求**期望奖励**对策略参数的梯度。设某条 `completion` 在当前策略下的概率为 `p`，利用对数导数恒等式 `grad(p) = p * grad(log(p))`，就能把对所有可能序列的无穷求和，改写成从策略抽样得到的期望：

```java
// 概念上的 Monte Carlo 梯度估计（最大化 reward）
for (Rollout r : onPolicySamples) {
    grad.addInPlace(gradLogProbability(r.completion()).multiply(r.reward()));
}
grad.divideInPlace(onPolicySamples.size());
```

在代码里落地时，自回归序列的 `logProbability` 就是每一步 Token 对数概率之和。因此我们可以先采样出整条轨迹，再用 teacher forcing 前向重算一遍各步的 log-prob，最后构造可微损失：

```java
Loss policyLoss(Rollout r) {
    DifferentiableScalar logp = policy.logProbabilityDifferentiable(
            r.prompt(), r.completion());
    return Loss.of(logp.multiply(-r.reward()));
}
```

注意理解这段代码里的计算图边界：

- `r.reward()` 在这里只是一个固定常数系数，不需要对评分器或采样过程求导。这正是 REINFORCE（score function estimator）的核心思想。
- 上式是序列级别的平均目标；不要随手给每条样本再除以各自的回答长度，否则等于悄悄改变了优化目标。

## 46.6 Baseline 为什么不会改变期望梯度？

原始 REINFORCE 有一个著名毛病：方差很大。假如某个问题下所有回答的 `reward` 都在 10 左右，梯度就会把每条采样轨迹都往死里推，只是推的力度略有不同，噪声极高。

如果在 `reward` 上减去一个不依赖当前 `action` 的基准线 `baseline(state)`，情况会好得多——由于策略在所有可能动作上的概率之和恒为 `1`，`grad(log p(action))` 的期望恰好为 `0`，因此 `baseline` 的贡献在数学期望上会完全抵消，却能显著压低方差：

```java
double advantage = rollout.reward() - baseline.predict(prompt);
Loss loss = Loss.of(logp.multiply(-advantage));
```

当 `advantage` 为正时，训练会提高这条采样轨迹的概率；为负时则压低它的概率。

踩坑提示：如果 `baseline` 本身也是个带参数的模型，计算 `policyLoss` 时务必对 `advantage` 做 stop-gradient，避免把不必要的求导项混进策略梯度里。

## 46.7 为什么不能无限追逐 Reward Model？

Reward Model 毕竟只是人类偏好的近似代理，不是完美真理。如果放任策略一味追逐高分，模型很快会学会各种投机套路——输出评分器偏爱但实际质量糟糕的内容，这就是常说的 reward hacking（过度优化）。

常见的防线是在目标里加一项 KL 惩罚，拉住当前策略不要偏离参考模型太远：

```java
record AlignmentObjective(double reward, double klPenalty, double beta) {

    double value() {
        return reward - beta * klPenalty;
    }
}
```

这里很容易混淆样本值和期望值：对单条序列而言，对数概率差 `logPi - logReference` 完全可以是负数；只有当它**在当前策略分布下取期望**时，才等于 KL 散度。

参考模型通常是固定不变的 SFT checkpoint。实际算法既可以采用逐 Token KL、近似估计器，也可以把 KL 当成独立惩罚项——关键在于必须写清楚计算所依附的采样分布与梯度路径。

因此评估 RLHF 时，绝不能只盯着训练集的 `reward` 曲线往上涨，而要同时追踪真实任务或人类偏好盲测、Reward 分数、KL 散度、生成长度变化，以及通用能力是否出现回归。参考 [InstructGPT](https://arxiv.org/abs/2203.02155)。

下一章：采样 Rollout 的成本很高，我们希望同一批样本能反复做多轮优化，但又不能让新策略一脚跨出旧策略的分布。这就是 PPO 要解决的问题。

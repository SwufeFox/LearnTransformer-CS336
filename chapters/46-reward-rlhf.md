---
title: '答案不唯一，那就学习什么样的答案更好'
subtitle: 'Reward Model、RLHF 与 Policy Gradient'
description: '从成对偏好推导奖励模型，再通过 log-prob 梯度理解自回归策略优化及 KL 约束。'
---

SFT 需要一个具体的目标回答。但同一个问题可能有许多合理答案，人工也很难为每个问题写出最优文本。我们可以收集成对偏好，让模型学习一个评分函数，再用它优化生成策略。

## 46.1 偏好数据的强类型结构

```java title="cs336/PreferencePair.java"
record Prompt(TokenSequence tokens) {}
record Completion(TokenSequence tokens) {}
record PreferencePair(Prompt prompt,Completion chosen,Completion rejected) {}
```

chosen 与 rejected 对应同一 prompt。数据可以来自人类排序、经验证的自动评分或明确的任务规则。必须记录标注协议与来源；一个被标为 chosen 的答案不意味着绝对正确，只说明在该标注条件下更受偏好。

## 46.2 Reward Model：返回一个标量

```java title="cs336/RewardModel.java"
interface RewardModel {
    double score(Prompt prompt,Completion completion);
}
```

一种实现将 prompt 与 completion 送入 Transformer，取最后一个有效位置的隐藏向量，通过一个标量线性头得到 reward。

```java
HiddenState last = backbone.forward(join(prompt,completion)).lastValid();
double reward = scalarHead.forward(last.vector()).values()[0];
```

Reward 不是概率，也不要求限制在 [0,1]。它仅在相对比较和后续算法定义下有意义。奖励模型训练与评估时同样要处理聊天模板、padding 与终止位置。

## 46.3 从概率模型推导 Preference Loss

Bradley–Terry 模型假设 chosen 胜过 rejected 的概率为 sigmoid(rChosen-rRejected)。最大似然对应以下负对数损失：

```java title="cs336/PreferenceLoss.java"
static double softplus(double x) {
    return Math.max(x,0.0)+Math.log1p(Math.exp(-Math.abs(x)));
}
static double pairLoss(double chosen,double rejected) {
    return softplus(rejected-chosen);
}
```

```data title="奖励差值与偏好损失"
chosen-rejected | Loss
-2 | 2.1269
0 | 0.6931
2 | 0.1269
5 | 0.0067
```

损失只取决于两者差值；把同一个常数加到所有 reward，不会改变偏好预测。这意味着 reward 的绝对原点并不由偏好数据唯一确定。训练时实际使用可微 Tensor/Scalar 运算，上面的 double 版本只用于验证数值。

## 46.4 强化学习的对象是策略

```java title="cs336/Policy.java"
interface Policy {
    ProbabilityDistribution next(Prompt prompt,Completion prefix);
    double logProbability(Prompt prompt,Completion completion);
}
record Rollout(Prompt prompt,Completion completion,
    double reward,List<Double> behaviorLogProbs) {}
```

策略就是当前语言模型。State 是 prompt 与已生成的前缀；Action 是下一个 Token；Trajectory 是生成的 completion；Reward 评价最终轨迹（也可以存在过程奖励）。

```mermaid title="RLHF 的两阶段反馈循环"
flowchart LR
  A["偏好数据"] --> B["训练 Reward Model"]
  B --> C["固定的评分器"]
  D["当前 Policy"] --> E["采样 Completion"]
  E --> C --> F["Reward"]
  F --> G["策略更新"] --> D
```

与 SFT 不同，训练样本由当前或近期策略生成，分布会随着策略变化。Rollout 要记录采样所用的 policy 版本及每个 action 的 log probability。

## 46.5 为什么 Reward 不能直接 backward？

假设生成了两个离散 Token，评分器返回 5。即使评分器是可微网络，`sample()` 产生离散索引，不能将普通链式法则直接穿过采样操作来更新模型。

我们需要求期望奖励对策略参数的梯度。设某条 completion 的概率为 p，利用恒等关系 `grad(p) = p * grad(log(p))`，可以把对所有可能序列的求和转化为从策略抽样的期望。

```java
// 概念上的 Monte Carlo 梯度估计（最大化 reward）
for (Rollout r : onPolicySamples) {
    grad.addInPlace(gradLogProbability(r.completion()).multiply(r.reward()));
}
grad.divideInPlace(onPolicySamples.size());
```

自回归序列的 logProbability 是每一步 log probability 的和，所以可以在采样后用 teacher forcing 重算这条轨迹的 token log-probs，再执行可微损失：

```java
Loss policyLoss(Rollout r) {
    DifferentiableScalar logp = policy.logProbabilityDifferentiable(
        r.prompt(),r.completion());
    return Loss.of(logp.multiply(-r.reward()));
}
```

Reward 被当作固定系数，不需要对评分器或采样过程求导。这是 REINFORCE / score function estimator 的核心。上式是序列级平均目标；随意再除以各回答长度会改变优化目标。

## 46.6 Baseline 为什么不会改变期望梯度？

若减去一个不依赖当前 action 的 baseline b(state)，由于策略概率和为 1，期望 `grad(log p(action))` 为 0，因此 b 的贡献在期望上抵消。

```java
double advantage = rollout.reward() - baseline.predict(prompt);
Loss loss = Loss.of(logp.multiply(-advantage));
```

Advantage 为正时提高 sampled action/trajectory 的概率；为负时降低。baseline 主要减少方差，尤其当同一 prompt 的奖励整体偏高或偏低时。若 baseline 自身参与 policy loss 的反向，需要 stop-gradient，避免引入额外求导项。

## 46.7 为什么不能无限追逐 Reward Model？

奖励模型只是人类偏好的代理。策略可以发现奖励模型喜欢但实际质量不高的模式，称为 reward hacking 或过度优化。一个常用约束是保持策略不要远离参考模型。

```java
record AlignmentObjective(double reward,double klPenalty,double beta) {
    double value() { return reward-beta*klPenalty; }
}
```

序列级 KL 的样本项为 `logPi - logReference`，在策略分布下求期望才是 KL（单个样本可以为负）。参考模型通常是固定的 SFT checkpoint。实际算法可使用逐 Token KL、近似估计或独立 penalty，须写清楚计算分布与梯度路径。

评价 RLHF 应同时看真实任务/人类偏好、奖励分数、KL、长度变化及通用能力回归，不能只盯住训练 reward。参考 [InstructGPT](https://arxiv.org/abs/2203.02155)。

下一章：Rollout 很贵，希望同一批样本能做多次优化，又不能让新策略一下子偏离旧策略太远。这就是 PPO 的问题。

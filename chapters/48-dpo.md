---
title: '直接优化偏好，不必先训练一个奖励网络'
subtitle: 'Direct Preference Optimization（DPO）'
description: '从 KL 正则的最优策略推导隐式奖励与成对对数概率目标，理解 reference 和离线偏好的限制。'
---

PPO 的系统非常复杂。若我们已经有同一 prompt 下 chosen/rejected 的数据，能否直接调整语言模型，而不显式拟合 Reward Model，也不在每个训练步在线生成轨迹？DPO 提供了一种答案。

## 48.1 从 KL 正则化的奖励目标出发

设固定 prompt x，参考策略 ref 在所有 completion y 上给出概率。我们希望最大化策略期望奖励，同时惩罚策略偏离参考的 KL。对应目标是 `E_policy[reward - beta * log(policy/ref)]`。

如果不考虑神经网络参数化的限制，且 reward 固定、beta>0、policy 支持集与 reference 兼容，则该目标的最优分布满足：

```java
double unnormalizedLogWeight(double logRef,double reward,double beta) {
    return logRef + reward/beta;
}
```

将所有未归一化权重进行 Softmax，就得到 `policy*(y|x) = ref(y|x) * exp(r(y,x)/beta) / Z(x)`。这里 Z 是按 prompt 归一化的 partition function。

为什么？把最优候选分布代回原目标，可以将其写成常数 `beta*log(Z)` 减去 `beta*KL(policy || policy*)`。KL 非负，所以在 policy=policy* 时达到最大。这个推导是在可行分布上进行，不意味着有限参数 Transformer 总能精确达到该最优解。

## 48.2 将奖励反解成概率比

对上式取对数并整理：

```java
double implicitReward(double logPolicy,double logReference,
                      double beta,double logZ) {
    return beta*(logPolicy-logReference+logZ);
}
```

我们不必计算 Z。因为偏好数据比较的是同一个 prompt 的两个 completion，Z(x) 在做差时抵消。

```java
double rewardDifference(double policyChosen,double policyRejected,
                        double refChosen,double refRejected,double beta) {
    return beta*((policyChosen-refChosen)-(policyRejected-refRejected));
}
```

注意：这里的 logProbability 是整个 completion 的条件对数概率之和。不是单独看第一个 Token，不是 prompt 的 log probability，也不是两个序列的 PPL。

## 48.3 DPO Loss

将隐式奖励差值放入第 46 章的 Bradley–Terry preference loss：

```java title="cs336/DpoLoss.java"
record PairLogProbs(double policyChosen,double policyRejected,
    double referenceChosen,double referenceRejected) {}
static double dpoLoss(PairLogProbs p,double beta) {
    double z=beta*((p.policyChosen()-p.referenceChosen())
                  -(p.policyRejected()-p.referenceRejected()));
    return Math.max(-z,0.0)+Math.log1p(Math.exp(-Math.abs(z)));
}
```

```data title="假设 beta=0.1 的成对概率账"
对象 | chosen logp | rejected logp | 差值
Reference | -5 | -6 | 1
Policy 初始 | -5 | -6 | 1
Policy 更新后 | -4 | -8 | 4
```

初始 margin 为 0，Loss 为 log(2)≈0.6931。更新后 margin=0.3，Loss≈0.5544。这表示相比 reference，policy 对 chosen 相对于 rejected 的偏好增强了。DPO 不要求 chosen 的绝对概率每一步都上升；它直接优化的是相对 log ratio。

## 48.4 为什么 reference 不能随便删掉？

假设 chosen 与 rejected 在基础语言模型中原本就有很大的概率差，直接做两者 logp 差会把原有语言偏好与新偏好混在一起。reference 让模型学习相对于既有策略的变化。

```java title="cs336/DpoBatch.java"
record DpoExample(PreferencePair pair,
    double frozenReferenceChosen,double frozenReferenceRejected) {}
```

固定 reference 可以在训练前缓存每个样本的 log-prob，降低 GPU 内存需求。缓存必须绑定 reference checkpoint、tokenizer、模板、截断与 mask 规则；任意一项变化都可能使旧缓存失效。

## 48.5 可微训练步骤

```java
for (DpoExample example : batch) {
    DifferentiableScalar pc=policy.logProb(example.pair().prompt(),
        example.pair().chosen());
    DifferentiableScalar pr=policy.logProb(example.pair().prompt(),
        example.pair().rejected());
    DifferentiableScalar margin=pc.subtract(example.frozenReferenceChosen())
        .subtract(pr.subtract(example.frozenReferenceRejected())).multiply(beta);
    totalLoss=totalLoss.add(margin.negate().softplus());
}
totalLoss.divide(batch.size()).backward();
optimizer.step(lr);
```

pc、pr 保留计算图，reference 值固定。每个 completion 的 log-prob 由其自身前缀、causal mask 和 response mask 决定。不要混淆训练时 tokenizer 对拼接边界的处理：prompt+completion 应按一致的模板编码，response 起始位置需要经过实际 Token 序列校验。

## 48.6 与 PPO 的差别

| 项目 | DPO | 典型 PPO-RLHF |
| --- | --- | --- |
| 训练数据 | 静态偏好对 | 当前/近期策略 rollout |
| 显式 Reward Model | 不需要 | 通常需要或使用规则奖励 |
| Critic | 不需要 | 通常需要 |
| 更新目标 | 成对概率比 | 策略代理目标 + 价值目标 |
| 新轨迹探索 | 训练目标本身不生成 | 可以在线探索 |

DPO 的推导依赖 KL 正则最优策略与 Bradley–Terry 偏好模型等假设。它不是「PPO 数值上完全等价的快捷实现」，也不是普遍不需要在线采样的 RL 替代品。离线偏好数据质量与覆盖范围限制最终表现。

## 48.7 beta 的意义与评价

beta 来自 KL 正则的目标温度/惩罚系数，在 DPO 中直接影响 margin 的缩放。固定数据下，不能简单说 beta 越大实际 KL 一定越小，因为优化器、模型容量和训练步骤同样影响结果。

报告 preference accuracy、chosen/rejected 的独立 log-prob、reference KL 估计、实际任务、人类评价和长度分布。偏好对如果系统性地让长答案获胜，模型可能学到冗长而不是质量。应加入长度控制和独立评分。

参考 [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)。下一章：如果任务可以自动验证，就可以让模型在线尝试，并用同一问题下多个答案的相对表现构造优势，而不必维护价值网络。

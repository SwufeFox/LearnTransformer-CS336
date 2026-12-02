---
title: '直接优化偏好，不必先训练一个奖励网络'
subtitle: 'Direct Preference Optimization（DPO）'
description: '从 KL 正则的最优策略推导隐式奖励与成对对数概率目标，理解 reference 和离线偏好的限制。'
---

上一章的 PPO 工程链路很重：要维护好几个模型副本，还要在训练循环里现场采样。

反过来想，如果我们手里已经有一批同一 `prompt` 下的 `chosen` / `rejected` 成对偏好数据，能不能既不显式拟合一个 Reward Model，也不在每一步在线生成新轨迹，直接调整语言模型本身？

DPO（Direct Preference Optimization）给出的思路是：把奖励函数从 KL 正则的最优解里「反解」出来，直接用策略自己的对数概率去拟合偏好。

## 48.1 从 KL 正则化的奖励目标出发

固定一个 `prompt` `x`，参考策略 `ref` 在所有可能的 `completion` `y` 上给出条件概率分布。

回顾第 46 章的对齐目标：我们希望最大化策略的期望奖励，同时惩罚它偏离参考策略的 KL 散度，即最大化 `E_policy[reward - beta * log(policy / ref)]`。

如果不考虑神经网络参数化的限制，且 `reward` 固定、`beta > 0`、`policy` 与 `ref` 的支撑集兼容，那么使这个目标达到最大值的最优分布，其未归一化对数权重恰好满足：

```java
double unnormalizedLogWeight(double logRef, double reward, double beta) {
    return logRef + reward / beta;
}
```

把所有 `y` 的未归一化权重做一次 Softmax，就得到最优闭式解 `policy*(y | x) = ref(y | x) * exp(r(y, x) / beta) / Z(x)`，其中 `Z(x)` 是对同一 `prompt` 下所有回答求归一化时的配分函数（partition function）。

为什么它一定是最优解？把 `policy*` 代回原始目标函数，经过代数整理可以写成常数 `beta * log(Z)` 减去 `beta * KL(policy || policy*)`。因为 KL 散度永远非负，目标函数就在 `policy = policy*` 时取到最大值。

这里要留一个理论边界：这个推导是在「任意可行分布」空间上成立的，并不意味着有限参数量的 Transformer 总能精确收敛到那个全局最优解。

## 48.2 将奖励反解成概率比

既然 `policy*` 和 `r(y, x)` 之间存在一一对应关系，我们就能把等式倒过来，用策略与参考策略的对数概率比来表达隐式奖励：

```java
double implicitReward(
        double logPolicy,
        double logReference,
        double beta,
        double logZ) {
    return beta * (logPolicy - logReference + logZ);
}
```

正常情况下，`Z(x)` 需要对词表长度的指数级序列求和，根本算不出来。但巧就巧在，偏好数据比较的是**同一个 `prompt`** 下的两个回答——两者的 `logZ(x)` 完全相同，一做减法就自然抵消了：

```java
double rewardDifference(
        double policyChosen,
        double policyRejected,
        double refChosen,
        double refRejected,
        double beta) {
    return beta * ((policyChosen - refChosen) - (policyRejected - refRejected));
}
```

写代码时注意一个常见误区：这里的 `logProbability` 指的是整段 `completion` 的条件对数概率之和——既不是只看第一个 Token，也不能把 `prompt` 自身的对数概率算进去，更不是拿两个序列的 PPL 来相减。

## 48.3 DPO Loss

把上面消掉 `Z(x)` 之后的隐式奖励差值，直接塞进第 46 章推导的 Bradley–Terry 偏好损失里，就得到了 DPO Loss：

```java title="cs336/DpoLoss.java"
record PairLogProbs(
        double policyChosen,
        double policyRejected,
        double referenceChosen,
        double referenceRejected) {
}

static double dpoLoss(PairLogProbs p, double beta) {
    double z = beta * ((p.policyChosen() - p.referenceChosen())
            - (p.policyRejected() - p.referenceRejected()));
    return Math.max(-z, 0.0) + Math.log1p(Math.exp(-Math.abs(z)));
}
```

看一组具体的数字变化，感受一下 DPO 到底在推什么：

```data title="假设 beta=0.1 的成对概率账"
对象 | chosen logp | rejected logp | 差值
Reference | -5 | -6 | 1
Policy 初始 | -5 | -6 | 1
Policy 更新后 | -4 | -8 | 4
```

- 训练刚开始时，策略和参考模型完全一样，`margin` 为 `0`，对应损失为 `log(2) ≈ 0.6931`。
- 更新之后，`(-4 - (-5)) - (-8 - (-6)) = 3`，乘以 `beta = 0.1` 得到 `margin = 0.3`，损失下降到约 `0.5544`。

请特别注意最后一个直觉：**DPO 并不要求 `chosen` 的绝对概率每一步都往上走**；它直接优化的是相对于 `reference` 而言，`chosen` 与 `rejected` 之间的相对对数概率比。

## 48.4 为什么 reference 不能随便删掉？

既然直接拉大 `chosen` 和 `rejected` 的对数概率差也能降损失，为什么还要费劲保留一个 `reference`？

假设在基础语言模型里，`chosen` 和 `rejected` 原本就有很大的先验概率差（比如一个常见句式和一个冷僻句式）。如果拿掉 `reference` 直接对两者做差，训练会把语言模型原有的语言先验和新学的偏好信号搅在一起。保留 `reference`，才能让优化聚焦在「相对于既有策略该怎么偏」这件事上。

```java title="cs336/DpoBatch.java"
record DpoExample(
        PreferencePair pair,
        double frozenReferenceChosen,
        double frozenReferenceRejected) {
}
```

因为 `reference` 在训练全程冻结不变，工程上可以在正式开训前把每条样本的参考对数概率预先算好并缓存下来，省下训练时多放一份参考模型的显存。

但这份缓存有一条硬性契约：它必须严格绑定当时的 `reference` checkpoint、tokenizer、聊天模板、截断规则以及 mask 逻辑。只要其中任何一项改了，旧缓存就会 silently 失效。

## 48.5 可微训练步骤

缓存好参考值之后，一个微批量的 DPO 训练步写起来非常紧凑：

```java
for (DpoExample example : batch) {
    DifferentiableScalar pc = policy.logProb(
            example.pair().prompt(), example.pair().chosen());
    DifferentiableScalar pr = policy.logProb(
            example.pair().prompt(), example.pair().rejected());
    DifferentiableScalar margin = pc.subtract(example.frozenReferenceChosen())
            .subtract(pr.subtract(example.frozenReferenceRejected()))
            .multiply(beta);
    totalLoss = totalLoss.add(margin.negate().softplus());
}

totalLoss.divide(batch.size()).backward();
optimizer.step(lr);
```

这里 `pc` 和 `pr` 必须保留完整的 Autograd 计算图，而 `frozenReferenceChosen` 与 `frozenReferenceRejected` 只是冻结常量。每个 `completion` 的对数概率依然由它自己的前缀、causal mask 和 response mask 共同决定。

最容易在这里踩的坑出在 tokenizer 拼接边界上：必须把 `prompt + completion` 按与推理一致的聊天模板拼好再整体编码，然后对照真实 Token 序列校验 `response` 的起始下标——分别编码再拼接往往会在交界处拆出不同的 BPE Token，导致算错位置。

## 48.6 与 PPO 的差别

把 DPO 和上一章的 PPO 并排放在一起，两者的系统取舍一目了然：

| 项目 | DPO | 典型 PPO-RLHF |
| --- | --- | --- |
| 训练数据 | 静态偏好对 | 当前/近期策略 rollout |
| 显式 Reward Model | 不需要 | 通常需要或使用规则奖励 |
| Critic | 不需要 | 通常需要 |
| 更新目标 | 成对概率比 | 策略代理目标 + 价值目标 |
| 新轨迹探索 | 训练目标本身不生成 | 可以在线探索 |

也要警惕一种常见误解：DPO 的数学等价性建立在「KL 正则最优策略」和「Bradley–Terry 偏好模型」等假设之上。它并不是「PPO 在数值上完全等价的快捷版」，也不能在需要在线探索的场景里无条件替代 RL——离线偏好数据的质量与覆盖范围，直接决定了它的天花板。

## 48.7 beta 的意义与评价

`beta` 源自 KL 正则目标里的温度/惩罚系数，在 DPO 中直接控制 `margin` 的缩放尺度。不过在固定离线数据集上，不能简单断言「`beta` 越大，实际 KL 散度就一定越小」，因为优化器状态、模型容量和训练步数同样会影响参数最终偏移的幅度。

评估 DPO 实验时，建议把下面几项指标一起摊开来看：

- Preference accuracy 以及 `chosen` / `rejected` 各自独立的 log-prob 变化（防止两者同时暴跌、只靠相对差值降 Loss）
- 相对于 `reference` 的 KL 估计值
- 真实下游任务表现与人工盲测偏好
- 生成长度分布

尤其要防备长度偏差（length bias）：如果训练用的偏好对系统性地偏向更长的回答，模型很快会学会「用啰嗦凑字数」而不是提高回答质量。报告结果时务必加上长度控制与独立评分。

参考 [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)。

下一章：如果任务本身就能用程序自动验证对错（比如数学和代码），我们还可以让模型在同一个问题上多试几次，直接用组内相对表现构造优势——连独立的价值网络都省掉。

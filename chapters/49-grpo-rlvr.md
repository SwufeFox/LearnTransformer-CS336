---
title: '让模型多试几次，再奖励真正通过验证的轨迹'
subtitle: 'GRPO、RLVR 与推理强化学习'
description: '从可验证奖励和组内相对优势推导 GRPO，理解采样、KL、长度偏差和奖励投机。'
---

上一章的 DPO 在现成偏好数据上优化。数学、代码和某些结构化任务具有可执行的验证规则，可以在训练时直接判断模型生成结果是否成功。RLVR（Reinforcement Learning with Verifiable Rewards）描述的就是这一类奖励来源；GRPO 是一种可用于该场景的策略优化算法，两者不是同一个概念。

## 49.1 把验证器从模型中拆开

```java title="cs336/Verifier.java"
record VerificationResult(boolean passed,double reward,String reason) {}
interface Verifier {
    VerificationResult evaluate(Prompt prompt,Completion completion);
}
```

数学任务可以检查最终数值或符号等价性；代码任务可以在隔离的沙箱中运行独立测试。生成答案应视为不可信输入，验证器需要限制 CPU、内存、运行时间和文件/网络权限。不能让模型提交的代码修改验证器本身。

```java
record ReasoningTask(Prompt prompt,String expectedAnswer,
                     String verifierVersion) {}
```

验证最终答案不代表验证全部推理过程。一个模型可能碰巧猜对答案，或者利用评分漏洞。要用未见题目、独立测试及错误案例审计检查真实性能。

## 49.2 同一个问题采样多个回答

```java title="cs336/RolloutGroup.java"
record RolloutGroup(Prompt prompt,List<Rollout> samples,String behaviorVersion) {
    public RolloutGroup { samples=List.copyOf(samples); }
}
```

对每个 prompt 生成 G 条 completion，用同一验证规则得到 reward。与 PPO 不同，GRPO 常用组内 reward 统计构造 baseline，不依赖单独的 Critic。

```data title="一道题的 4 个独立采样结果（示例）"
Completion | 是否正确 | Reward
A | 是 | 1
B | 否 | 0
C | 是 | 1
D | 否 | 0
```

平均奖励为 0.5，使用总体标准差的示意实现为 0.5。正确轨迹的相对优势约为 +1，错误轨迹约为 -1。

## 49.3 Group Relative Advantage

```java title="cs336/GroupAdvantage.java"
static double[] advantages(double[] rewards,double epsilon) {
    if (rewards.length<2 || epsilon<=0) throw new IllegalArgumentException();
    double mean=Arrays.stream(rewards).average().orElseThrow();
    double variance=0;
    for (double r : rewards) variance+=(r-mean)*(r-mean);
    double std=Math.sqrt(variance/rewards.length);
    double[] result=new double[rewards.length];
    for (int i=0;i<rewards.length;i++)
        result[i]=(rewards[i]-mean)/(std+epsilon);
    return result;
}
```

本文采用总体标准差加 epsilon；实际 GRPO 变体可能使用样本标准差、只去均值或其他归一化。所有奖励相同则本组 advantage 全为零。此时 policy gradient 部分没有区分信号；若仍有 KL 或其他正则项，它们可以继续产生梯度。

组内 baseline 包含当前样本本身，与第 46 章独立于 action 的 baseline 假设不完全相同；标准差归一化也会改变各题的梯度权重。因此不要把 GRPO 的代理梯度说成任意条件下无偏的原始 reward 梯度。

## 49.4 Token-level Policy Ratio

```java
record PolicyToken(TokenId action,double oldLogProb,double refLogProb,
                   boolean valid) {}
```

对 rollout 中每个有效 response Token，使用当前策略与行为策略的概率比。将同一 completion 的 sequence advantage 分配给其有效 Token，再使用类似 PPO 的 clipping。

```java
double tokenSurrogate(double newLogP,double oldLogP,double advantage,double eps) {
    double ratio=Math.exp(newLogP-oldLogP);
    double clipped=Math.max(1-eps,Math.min(1+eps,ratio));
    return Math.min(ratio*advantage,clipped*advantage);
}
```

这段 double 版本用于数值检查，训练中 newLogP 必须是可微类型，advantage、old/ref log-prob 都冻结。原始 GRPO 常用逐 completion 有效 Token 平均，再对组中回答取平均；其他变体改变归一化方式以应对长度偏差。

## 49.5 Reference KL

一个常见的非负逐 Token KL 估计形式是：

```java
static double sampleKl(double logPolicy,double logReference) {
    double d=logReference-logPolicy;
    return Math.expm1(d)-d;
}
```

在从 policy 采样且两分布支持兼容的条件下，其期望等于 KL(policy||reference)。单个样本上该表达式非负。训练若使用旧策略采样的轨迹，当前策略 KL 的估计不再自动满足上述期望关系，需明确代理目标与可能的 importance correction。不同 GRPO 实现可以省略 KL、采用其他估计或设置不同系数。

```java
double maximize = tokenSurrogate(newLogP,oldLogP,advantage,eps)
                  - beta*sampleKl(newLogP,refLogP);
double loss = -maximize;
```

## 49.6 完整循环：采样比反向可能更贵

```java
for (PromptBatch batch : prompts) {
    String behaviorVersion=actor.version();
    List<RolloutGroup> groups=collector.sampleGroups(actor,batch,G);
    List<GroupTrainingExample> examples=verifyAndNormalize(groups,verifier);

    for (int epoch=0;epoch<updateEpochs;epoch++) {
        optimizer.zeroGrad();
        Loss loss=grpoLoss(actor,reference,examples);
        loss.backward();
        optimizer.step(lr);
    }
    logBehaviorVersion(behaviorVersion);
}
```

每组回答使用同一行为策略与一致的采样规则，保留旧 log-prob。Actor 每轮更新之后不能重新计算 old log-prob 来冒充行为策略。若多 epoch 导致策略变化过大，应通过限制更新轮数、KL 监控或重新采样处理。

## 49.7 G、任务难度与有效梯度

假设每条轨迹独立成功概率为 p，二元奖励。一个 G 大小的组拥有正负样本的概率为 `1 - p^G - (1-p)^G`。

```data title="G=8，假设独立同分布的非恒定奖励概率"
单次成功率 | 有正有负的概率
0.01 | 0.0773
0.10 | 0.5695
0.50 | 0.9922
0.90 | 0.5695
0.99 | 0.0773
```

题目太难，所有回答都错；题目太简单，所有回答都对，组内学习信号都很少。提高 G 可以增加多样性，但增加 rollout 成本。课程学习可选择成功率处于合适区间的题，同时保留真实目标分布上的独立评估，避免只学会训练筛选器偏好的题型。

## 49.8 推理训练的几个陷阱

逐回答平均与逐 Token 平均会产生不同的长短回答权重；最大长度截断可能将还未结束的回答判错；格式奖励过强会诱导模型只优化格式；不可靠的解析器可能允许无效答案通过。应同时报告 pass@1、pass@k、长度分布、有效梯度组比例、采样成本和多种验证器的结果。

```java
record ReasoningRunMetrics(double exactMatch,double meanReward,
    double nonConstantGroupFraction,double meanCompletionTokens,
    double approximateKl,long generatedTokens) {}
```

GRPO 不保证训练能够涌现新的推理能力。基座需要有足够的探索概率、数据和可靠奖励，训练是否改善未见任务只能由对照实验说明。

参考 [DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948)。下一章：将前面四十九章的组件组装成完整、可恢复、可审计的小模型训练工程。

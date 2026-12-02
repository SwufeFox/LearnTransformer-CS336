---
title: '让模型多试几次，再奖励真正通过验证的轨迹'
subtitle: 'GRPO、RLVR 与推理强化学习'
description: '从可验证奖励和组内相对优势推导 GRPO，理解采样、KL、长度偏差与奖励投机。'
---

上一章的 DPO 在现成的静态偏好数据上做优化。

而在数学、代码和部分结构化任务里，问题本身就带有可执行的验证规则——模型答完之后，程序可以直接判定这次尝试到底成没成功。

先区分两个经常被混用的词：**RLVR**（Reinforcement Learning with Verifiable Rewards）指「用可验证规则充当奖励来源」的训练范式，而 **GRPO**（Group Relative Policy Optimization）是适合这种场景的一种策略优化算法。两者不是同一个概念。

## 49.1 把验证器从模型中拆开

要跑 RLVR，先把评判对错的验证器独立成清晰接口：

```java title="cs336/Verifier.java"
record VerificationResult(boolean passed, double reward, String reason) {
}

interface Verifier {
    VerificationResult evaluate(Prompt prompt, Completion completion);
}
```

在不同领域，这个接口背后的实现截然不同：

- 数学题可以通过符号化简或数值容差检验最终答案是否等价。
- 代码题必须在隔离沙箱里运行独立单元测试。

这里有一条安全红线：**模型生成的文本必须一律视为不可信输入**。代码验证器必须严格限制 CPU、内存、运行超时以及文件与网络权限，绝不能让模型提交的代码反过来修改或欺骗验证器本身。

同时把任务规格与验证器版本绑定在一起：

```java
record ReasoningTask(
        Prompt prompt,
        String expectedAnswer,
        String verifierVersion) {
}
```

还要注意一个认识边界：验证最终答案正确，并不等于验证了整条推理过程都严谨。模型可能只是碰巧猜中数字，或者钻了评分规则的空子。真实推理能力必须靠未见题目、独立测试集以及错误样本人工审计来确认。

## 49.2 同一个问题采样多个回答

PPO 需要专门维护一个 Critic 网络来估计基线价值；GRPO 把它省掉了——它让当前策略对同一个 `prompt` 一口气采样 `G` 条回答，再用同一套验证规则分别打出 `reward`：

```java title="cs336/RolloutGroup.java"
record RolloutGroup(
        Prompt prompt,
        List<Rollout> samples,
        String behaviorVersion) {

    public RolloutGroup {
        samples = List.copyOf(samples);
    }
}
```

看一个 `G = 4` 的极小例子：

```data title="一道题的 4 个独立采样结果（示例）"
Completion | 是否正确 | Reward
A | 是 | 1
B | 否 | 0
C | 是 | 1
D | 否 | 0
```

这组结果的平均奖励是 `0.5`，按总体标准差算出的标准差也是 `0.5`。把组内均值当成基线、用标准差归一化后，两条正确轨迹的相对优势大约是 `+1`，两条错误轨迹大约是 `-1`——不用额外的 Critic，同一道题内部就已经分出了「比组内平均更好」和「比组内平均更差」。

## 49.3 Group Relative Advantage

把上面的组内相对优势写成标准化的 Java 函数：

```java title="cs336/GroupAdvantage.java"
static double[] advantages(double[] rewards, double epsilon) {
    if (rewards.length < 2 || epsilon <= 0) {
        throw new IllegalArgumentException();
    }
    double mean = Arrays.stream(rewards).average().orElseThrow();
    double variance = 0;
    for (double r : rewards) {
        variance += (r - mean) * (r - mean);
    }
    double std = Math.sqrt(variance / rewards.length);
    double[] result = new double[rewards.length];
    for (int i = 0; i < rewards.length; i++) {
        result[i] = (rewards[i] - mean) / (std + epsilon);
    }
    return result;
}
```

使用这段归一化逻辑时，需要看清三个理论与实现边界：

- 这里采用的是总体标准差加 `epsilon`；实际文献与工程中的 GRPO 变体也可能改用样本标准差、只减去均值不做标准差缩放，或其他归一化方案。
- 如果一组里所有样本的奖励完全相同（全对或全错），组内每条轨迹的 `advantage` 都会变成 `0`，策略梯度部分也就没有了区分信号（若目标里还挂着 KL 或其他正则项，那些项仍会产生梯度）。
- 组内均值 `mean` 包含了当前样本自己，这与第 46 章「基线必须独立于当前动作」的假设并不完全相同；除以标准差也会改变不同题目之间的梯度权重。因此不要把 GRPO 的代理梯度说成在任意条件下都是原始奖励的无偏梯度估计。

## 49.4 Token-level Policy Ratio

拿到每条回答的序列级优势之后，再落回到每个有效的生成 Token 上：

```java
record PolicyToken(
        TokenId action,
        double oldLogProb,
        double refLogProb,
        boolean valid) {
}
```

对 rollout 中每一个有效 response Token，计算当前策略与行为策略的概率比，把整条 completion 的 `advantage` 分配给它的所有有效 Token，并沿用 PPO 的截断机制：

```java
double tokenSurrogate(
        double newLogP,
        double oldLogP,
        double advantage,
        double eps) {
    double ratio = Math.exp(newLogP - oldLogP);
    double clipped = Math.max(1 - eps, Math.min(1 + eps, ratio));
    return Math.min(ratio * advantage, clipped * advantage);
}
```

同样提醒一遍：这里的 `double` 版本用于核对数值，真实训练时 `newLogP` 必须是保留计算图的可微类型，而 `advantage`、`oldLogProb` 和 `refLogProb` 都保持冻结。

另外，原始 GRPO 通常先在每条 completion 内部对有效 Token 取平均，再对组内所有回答取平均；后来的不少变体专门调整了这个归一化顺序，用来修正长短回答权重不均的问题。

## 49.5 Reference KL

为了防止策略在追求验证通过率时把语言分布彻底带偏，GRPO 常在目标里加上一个非负的逐 Token KL 估计：

```java
static double sampleKl(double logPolicy, double logReference) {
    double d = logReference - logPolicy;
    return Math.expm1(d) - d;
}
```

这个表达式在数学上很巧妙：因为不等式 `e^d - 1 - d >= 0` 恒成立，它在单个样本上永远非负；并且只要样本是从 `policy` 采样且两者支撑集兼容，它的期望就恰好等于 `KL(policy || reference)`。

但有一个容易被忽略的细节：当训练使用的是**旧策略**采样出来的轨迹时，直接把 `newLogP` 代入上式，其期望就不再自动满足上述 KL 恒等关系，必须明确界定所用的代理目标或补充重要性修正。不同实现也可以选择省略 KL、换用别的估计形式或调整系数 `beta`。

把代理目标和 KL 惩罚合起来，每个 Token 的最大化目标与最小化损失写成：

```java
double maximize = tokenSurrogate(newLogP, oldLogP, advantage, eps)
        - beta * sampleKl(newLogP, refLogP);
double loss = -maximize;
```

## 49.6 完整循环：采样比反向可能更贵

把整组采样、验证打分、组内优势归一化和多轮更新串起来：

```java
for (PromptBatch batch : prompts) {
    String behaviorVersion = actor.version();
    List<RolloutGroup> groups = collector.sampleGroups(actor, batch, G);
    List<GroupTrainingExample> examples = verifyAndNormalize(groups, verifier);

    for (int epoch = 0; epoch < updateEpochs; epoch++) {
        optimizer.zeroGrad();
        Loss loss = grpoLoss(actor, reference, examples);
        loss.backward();
        optimizer.step(lr);
    }

    logBehaviorVersion(behaviorVersion);
}
```

与预训练截然不同，推理强化学习的瓶颈经常不在反向传播，而在前段的 `sampleGroups`——每道题都要自回归生成 `G` 条长推理链，采样开销往往比梯度更新还要贵得多。

每一组回答都必须来自同一个行为策略与同一套采样配置，并完整保留当时的 `oldLogProb`。`actor` 在更新一轮之后，绝不能偷偷拿新权重重算 `oldLogProb` 来冒充行为策略；如果多轮 `epoch` 导致策略偏离过大，应当通过减少 `updateEpochs`、监控 KL 或重新采样来解决。

## 49.7 G、任务难度与有效梯度

组大小 `G` 选多大、题目难度选多高，直接决定每一步到底有多少有效梯度。

假设在二元奖励下，模型对某道题单次独立尝试的成功概率为 `p`。那么一组 `G` 次采样里**既有正样本又有负样本**（即奖励不是全 0 或全 1）的概率为 `1 - p^G - (1 - p)^G`。当 `G = 8` 时：

```data title="G=8，假设独立同分布的非恒定奖励概率"
单次成功率 | 有正有负的概率
0.01 | 0.0773
0.10 | 0.5695
0.50 | 0.9922
0.90 | 0.5695
0.99 | 0.0773
```

这张表解释了为什么推理 RL 很挑题：太难的题几乎全错，太简单的题几乎全对，两者在组内都很难产生对比信号。提高 `G` 能换来更高的多样性与有效组比例，代价是 Rollout 成本线性上涨。

实战中常配合课程学习（Curriculum），优先挑选成功率落在中间区间的题目；但一定要在真实目标分布上保留独立评估，避免模型只针对训练筛选器偏好的题型过拟合。

## 49.8 推理训练的几个陷阱

实际跑通推理强化学习时，问题往往不出在公式推导，而出在这四个工程陷阱里：

- **归一化带来的长度偏差**：逐回答平均与逐 Token 平均会给长回答和短回答赋予截然不同的梯度权重。
- **最大长度截断**：如果模型还在推导过程就被长度上限截断、进而被验证器一律判错，训练可能系统性地惩罚需要多步思考的难题。
- **格式奖励过强**：如果给思维链标签或格式分设了过高权重，模型会迅速学会「先把漂亮格式填满，推理内容胡乱应付」。
- **解析器漏洞**：脆弱的答案提取器或过宽的等价判断规则，会让无效甚至乱码的回答白白拿到奖励。

因此，一次严肃的推理训练监控至少要跟踪这几项指标：

```java
record ReasoningRunMetrics(
        double exactMatch,
        double meanReward,
        double nonConstantGroupFraction,
        double meanCompletionTokens,
        double approximateKl,
        long generatedTokens) {
}
```

报告结果时，应把 `pass@1`、`pass@k`、长度分布、有效梯度组比例（`nonConstantGroupFraction`）、采样 Token 总成本以及多种独立验证器的交叉检查一并列出来。

最后记住一条冷静的共识：GRPO 不会凭空「变出」全新的推理能力。基座模型本身必须先具备足够的探索概率、高质量数据支撑与可靠的奖励信号；训练是否真正改善了未见任务，只能交由严格的对照实验来回答。

参考 [DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300)、[DeepSeek-R1](https://arxiv.org/abs/2501.12948)。

下一章（全书收官）：把前面四十九章拆开讲透的所有接口、张量、优化器、检查点与验证环节接成一条咬合严密的闭环，看看什么才叫一套完整的训练系统。

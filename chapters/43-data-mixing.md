---
title: '一千亿个 Token 也可能是错误的配方'
subtitle: '数据质量、领域配比与合成数据'
description: '从 Token 加权混合、重复采样上限与质量审计出发，设计可复现、可比较的数据配方实验。'
---

上一章解决了网页清洗与去重问题。现在我们手里攒下了几个干净、合规的语料池：自然语言网页、源代码、数学题库、百科全书和金融文本。

紧接着的问题是：把它们塞进同一个训练循环时，各自应该占多大比例？同样是一千亿个 Token，全喂网页和按特定比例混入代码与数学，练出来的模型能力可能天差地别。

## 43.1 先定义数据池，不要先定义权重

配置混合比例前，必须先说清楚「比例」到底是对谁而言的。先把数据池和领域权重写进类型里：

```java title="cs336/DataPool.java"
record DomainId(String value) {
}

record DataPool(
        DomainId id,
        long uniqueTokens,
        String tokenizerHash,
        String datasetHash) {
}

record DomainWeight(DomainId id, double tokenFraction) {
}
```

初学者最常犯的错误，是按**文档篇数**去配比。一份代码源文件动辄 5,000 个 Token，一条网页短评可能只有 50 个 Token。如果每个领域各抽一篇文档，表面上是「五五开」，实际上代码贡献了接近 99% 的有效 Token！

因此训练配比必须按 **Token 占比** 来算：

```java
record MixtureRecipe(List<DomainWeight> weights, long tokenBudget) {
}

long targetTokens(MixtureRecipe recipe, DomainWeight w) {
    return Math.round(recipe.tokenBudget() * w.tokenFraction());
}
```

落实到代码里，还有三条容易漏掉的校验约束：

- 所有 `tokenFraction` 必须非负，且总和约等于 `1.0`；
- 经过 `Math.round` 四舍五入后，总和与 `tokenBudget` 之间往往会差几个 Token 的余数，需要有确定性的余数分配规则；
- 只有真正参与梯度更新的有效 Token 才计入配比统计，用来对齐长度的 `PAD` 绝不能算进预算里。

## 43.2 不同领域不能无限采样

有了目标配比，还得低头看看自己家里到底有多少存货。假设总训练预算固定为 100M Token，下面是三个领域常见的一组对比：

```data title="固定 100M 训练 Token 的虚构配方"
领域 | 可用唯一 Token M | 目标训练 Token M | 目标/可用
网页 | 200 | 50 | 0.25
代码 | 20 | 30 | 1.5
数学 | 5 | 20 | 4.0
```

网页池够大，只用了四分之一；代码因为只有 20M 唯一 Token，平均要重复读 1.5 遍；而数学只有 5M 存量却要占 20M 预算，平均得来回啃 4 遍。如果某个稀缺领域的目标权重定得过高，采样器就会把有限的几批样本反复喂给模型，很容易引发过拟合甚至记忆背诵。

因此，采样器接口除了吐出下一条序列，还必须持续追踪「总共吐出了多少」与「真正见过多少不重复内容」：

```java title="cs336/DomainSampler.java"
interface DomainSampler {
    TokenSequence next(DomainId domain);

    long emittedTokens(DomainId domain);

    long uniqueSeenTokens(DomainId domain);
}
```

工程上常拿 `emittedTokens / pool.uniqueTokens` 粗略估算一个领域的有效 epoch 数。但要注意，文档长短不一、加权非均匀采样以及序列拼接截断都会改变真实覆盖率——因此除了总 Token 数 `D`，最好同步记录唯一文档覆盖数、样本重复次数分布以及各领域的剩余配额。

## 43.3 Quality Filter 不是普适真理

既然高质量数据稀缺，能不能训练一个质量打分器，把网页里分最高的 10% 挑出来猛练？

```java
record QualityScore(double score, String modelVersion) {
}

interface QualityScorer {
    QualityScore evaluate(TextDocument document);
}
```

对于明显属于垃圾的规则——例如空白页、编码乱码、大段重复模板——过滤掉几乎稳赚不赔。但一旦用上了复杂的机器学习质量分类器，事情就不再绝对了：任何打分器都会把自身的训练分布偏见带进结果里。

如果一刀切只保留得分最高的那一小撮「看起来像百科或论文」的文本，语料库很快就会丢失方言表达、日常口语、特定工程代码风格以及低资源领域的内容。每次调高过滤阈值，都应该对比过滤前后的文档长度、语种、来源域名、主题分布、代码占比以及低资源语言覆盖率。记住：分类器给的 `score` 只是另一个模型的主观判断，并不自动等同于真实的知识价值。

## 43.4 怎样做数据配方消融？

调整数据配方非常容易变成「玄学调参」。要得出可靠结论，必须做严格控制变量的消融实验：固定模型架构、Tokenizer、总计算预算、总训练 Token 数、优化器和学习率 schedule，**只改 `MixtureRecipe` 这一项**（例如把基线的「80% 网页 + 20% 代码」改成实验组的「60% 网页 + 40% 代码」）。

```java title="cs336/MixtureExperiment.java"
record MixtureTrial(
        String id,
        MixtureRecipe recipe,
        long seed,
        String modelConfigHash,
        String trainingRecipeHash) {
}

record DomainEvaluation(DomainId domain, double nll, long evaluatedTokens) {
}
```

评测时，必须在网页、代码、数学等各自独立的保留验证集上分别汇报结果。如果最终需要压成一个综合加权指标，**权重必须在看到实验结果之前预先声明**——否则事后总能通过微调评测权重，「凑」出自己偏爱的那个配方赢的结果。

看一组假设的消融对照：

```data title="假设实验结果（非实测）"
配方 | Web NLL | Code NLL | Math NLL
A | 2.80 | 2.30 | 3.20
B | 2.90 | 2.05 | 3.15
```

可以看到，配方 B 明显改善了代码 NLL（`2.30 -> 2.05`）并略微改善了数学，代价是牺牲了一部分网页通用表达能力（`2.80 -> 2.90`）。这时不能只盯着代码那一行宣布「B 全面优于 A」：如果部署场景本来就明确偏向代码生成，按事先声明的任务权重选 B 合理；如果面向多用途场景，则应当保留 **Pareto 前沿** 上的几个候选配方，而不是强行捏出一个模糊总分。

## 43.5 动态混合与课程学习

混合比例也不必从第一 step 到最后一步死守静态。我们可以把配方写成随已处理 Token 数演化的调度函数：

```java
interface MixtureSchedule {
    MixtureRecipe at(long tokensProcessed);
}
```

典型做法是在训练前期吃大量多样化的通用语料打底，进入中后期（Mid-training）再逐步抬高高质量推理、代码与专业领域文本的比例。

也有团队尝试根据验证集难度动态调权——哪个领域 Loss 高就多采哪个。但这背后藏着一个经典陷阱：追着当前 Loss 最高的领域跑未必是最优策略，因为某些文本的 Loss 居高不下（例如随机哈希串、不可预测的噪声日志），本来就是学不出来的随机熵。任何动态采样策略都必须绑定固定的验证集、严格的总计算预算以及防止小池过度重复的上限保护。

## 43.6 Synthetic Data：合成的文本是不是新数据？

当真实世界的高质量推理和代码数据见底时，很多人会把目光投向让强模型批量生成合成数据（Synthetic Data）：

```java title="cs336/SyntheticRecord.java"
record SyntheticRecord(
        String generatorModel,
        String promptHash,
        String generationConfigHash,
        TextDocument generated,
        Optional<VerificationResult> verification) {
}
```

用强模型生成概念讲解、分步推理轨迹、代码单元测试、数据改写或结构化示例，确实能大幅降低人工标注成本。但它有两道逃不掉的限制：

- **生成越多，不代表新信息越多**：合成样本会忠实复制教师模型的事实错误、套话风格以及知识盲区；如果模型长期只拿自己的输出做闭环迭代训练，错误与分布坍缩会像滚雪球一样放大。
- **生成必须与独立验证解耦**：代码应当拿去实际编译并跑通独立单元测试，数学解答应当交给符号或程序验证器核验，事实性陈述要对照有授权的可信知识源。同时也要警惕验证器自身的漏洞——模型学会「钻空子通过测试」，不代表它真正解决了任务。千万不要把同一个生成模型的「自我打分评价」当成唯一的质量证明。

## 43.7 Distillation 与普通合成数据的区别

同样是向强模型借力，**知识蒸馏（Distillation）** 与普通合成文本在监督信号上有本质区别。

普通合成数据只让教师吐出最终文本序列，学生只能拿这串离散文字当硬标签（Hard Target）做常规的下一 Token 交叉熵。而如果能够拿到教师模型在每个位置上的完整 logits 或概率分布，就可以构造软目标（Soft Target）：

```java
record DistillationTarget(
        TokenSequence context,
        ProbabilityDistribution teacherDistribution) {
}
```

在同一套 Token 空间里直接最小化学生分布与教师分布之间的交叉熵，学生不仅能学到「正确答案是什么」，还能学到教师对其他候选答案的不确定性与相对概率排序。

但工程上有两项前提不能忽略：如果教师和学生用的是不同的 Tokenizer，就无法直接按 `TokenId` 逐位对齐概率，必须引入专门的词表映射方法，或者退回到纯文本层面的序列蒸馏；另外，大规模调用教师模型 API 产生合成数据或获取分布本身就要花钱和受使用条款约束，这笔开销必须老老实实记进实验总预算里。

## 43.8 数据版本是实验的一部分

最后，千万别把训练数据当成一次性的后台文件目录。把数据状态完整版本化，才能让实验真正可复现：

```java
record DatasetVersion(
        String manifestHash,
        String mixtureHash,
        String tokenizerHash,
        long effectiveTokens) {
}
```

训练过程中应当实时持久化已经消费过的 shard 列表、shuffle 随机种子以及精确的读取偏移量（offset）。中断恢复训练时，绝不能只记一个 `globalStep` 了事、任由数据加载器重新随机抽一批完全不同的文本续训。把语料配方、清洗清单和读取状态像模型代码一样严格做版本审计，很多看似玄学的训练波动自然就能查清来龙去脉。

下一章：数据洗好了、配方调好了、模型也终于训完了——但训练 Loss 一路降下来，就真的代表模型学会解决实际任务了吗？我们需要把评估从训练 Loss 中彻底独立出来。

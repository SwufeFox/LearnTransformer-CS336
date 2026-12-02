---
title: '一千亿个 Token 也可能是错误的配方'
subtitle: '数据质量、领域配比与合成数据'
description: '定义 Token 加权混合、重复采样与质量审计，设计可比较的数据配方实验。'
---

上一章解决了数据清洗和去重。现在假设我们有多个合法且可用的语料池：自然语言、代码、数学、百科、金融文本。训练时应该各取多少？

## 43.1 先定义数据池，不要先定义权重

```java title="cs336/DataPool.java"
record DomainId(String value) {}
record DataPool(DomainId id,long uniqueTokens,
                String tokenizerHash,String datasetHash) {}
record DomainWeight(DomainId id,double tokenFraction) {}
```

配比按文档数与按 Token 数可能完全不同。一个代码文件有 5000 Token，一条短文本只有 50 Token。若各采一个文档，代码贡献约 99% 的 Token，而不是 50%。

```java
record MixtureRecipe(List<DomainWeight> weights,long tokenBudget) {}
long targetTokens(MixtureRecipe recipe,DomainWeight w) {
    return Math.round(recipe.tokenBudget()*w.tokenFraction());
}
```

要求所有权重非负、总和约为 1；舍入后的余数应有确定性分配策略。只有实际参与训练的 Token 才计入 mix，padding 不计入。

## 43.2 不同领域不能无限采样

```data title="固定 100M 训练 Token 的虚构配方"
领域 | 可用唯一 Token M | 目标训练 Token M | 目标/可用
网页 | 200 | 50 | 0.25
代码 | 20 | 30 | 1.5
数学 | 5 | 20 | 4.0
```

代码需要至少部分重复，数学平均需要 4 遍。如果目标比例很高而唯一数据极少，采样器会反复消耗同一批样本。

```java title="cs336/DomainSampler.java"
interface DomainSampler {
    TokenSequence next(DomainId domain);
    long emittedTokens(DomainId domain);
    long uniqueSeenTokens(DomainId domain);
}
```

有效 epoch 数可以粗略估为 emittedTokens / pool.uniqueTokens，但真实不同文档长度、非均匀采样及重叠会改变覆盖率。应同时记录唯一文档数、重复分布和每个领域剩余配额，而不仅仅是总 D。

## 43.3 Quality Filter 不是普适真理

一些规则有明显意义，例如空页面、乱码、大量重复模板。更复杂的质量分类器则会引入它本身的数据偏差。

```java
record QualityScore(double score,String modelVersion) {}
interface QualityScorer {
    QualityScore evaluate(TextDocument document);
}
```

如果只保留质量得分最高的文本，可能让语料失去方言、技术表达或少数领域。要观察过滤前后长度、语言、来源、主题、代码占比以及少数群体/低资源语言的覆盖变化。分数是模型的判断，并不自动代表真实知识价值。

## 43.4 怎样做数据配方消融？

固定架构、tokenizer、计算预算、训练 Token 数、优化器与 schedule，仅修改配比。设 baseline 为 80% 网页、20% 代码，实验组改为 60% 网页、40% 代码。

```java title="cs336/MixtureExperiment.java"
record MixtureTrial(String id,MixtureRecipe recipe,
    long seed,String modelConfigHash,String trainingRecipeHash) {}
record DomainEvaluation(DomainId domain,double nll,long evaluatedTokens) {}
```

独立评估网页、代码、数学等 domain 的保留数据。计算一个加权总体指标之前先声明权重，否则可以通过改变评测权重人为挑出最好的配方。

```data title="假设实验结果（非实测）"
配方 | Web NLL | Code NLL | Math NLL
A | 2.80 | 2.30 | 3.20
B | 2.90 | 2.05 | 3.15
```

B 改善代码，牺牲部分网页质量；不应仅根据某一项宣称它全面优于 A。若部署目标明确偏代码，预先声明任务权重后再选模型。若目标多样，则保留 Pareto 前沿而不是强行压成一个模糊总分。

## 43.5 动态混合与课程学习

```java
interface MixtureSchedule {
    MixtureRecipe at(long tokensProcessed);
}
```

先训练通用语料，再增加高质量推理或领域文本，是一种 mid-training 策略。也可根据验证集困难程度调整采样权重。不过持续追逐当前 Loss 最大的领域未必最优，因为其 Loss 可能来自不可预测噪声。动态策略应有固定验证集、计算预算和防止过度重复的约束。

## 43.6 Synthetic Data：合成的文本是不是新数据？

```java title="cs336/SyntheticRecord.java"
record SyntheticRecord(String generatorModel,String promptHash,
    String generationConfigHash,TextDocument generated,
    Optional<VerificationResult> verification) {}
```

强模型可生成说明、推理轨迹、代码测试、改写或结构化示例。合成数据可以降低人工标注成本，但它可能复制教师错误、风格偏差和分布缺口。生成越多不代表信息越多；训练集若长期由自身输出闭环生成，错误或缺失模式可能积累。

最好把生成和验证分开。代码可编译并运行独立测试，数学结果可由程序验证，事实性内容可对照有授权的可信来源。验证器也可能有漏洞：模型学会通过测试不代表完成真实任务。不要让同一个模型的自我评价成为唯一质量证据。

## 43.7 Distillation 与普通合成数据的区别

教师只生成最终文本时，学生通常把该文本作为硬 Token target 训练。若能获取教师 logits 或概率分布，则可以用 soft target 交叉熵，在同一 Token 空间下学习教师的不确定性和其他可能答案。

```java
record DistillationTarget(TokenSequence context,
    ProbabilityDistribution teacherDistribution) {}
```

教师和学生 tokenizer 不同时，不能直接按 Token ID 比较概率；需要定义对齐方法，或退回文本序列蒸馏。调用教师 API 生成大量数据本身有成本和使用条款，必须计入实验预算。

## 43.8 数据版本是实验的一部分

```java
record DatasetVersion(String manifestHash,String mixtureHash,
    String tokenizerHash,long effectiveTokens) {}
```

训练过程中保存实际消费的 shard、shuffle seed 和 offset。恢复训练时不能只记总步数而重新随机抽取完全不同的数据。把语料配置视为可版本化实验参数，与模型代码一样审计。

下一章：模型是否真的学到了需要的能力？我们需要将评估从训练 Loss 中独立出来。

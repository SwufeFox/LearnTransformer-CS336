---
title: 'Loss 下降，不等于任务已经解决'
subtitle: 'Evaluation、污染控制与消融实验'
description: '区分概率、任务、统计与系统评估，构造可复现基线及严格的实验决策。'
---

预训练优化的是下一 Token 预测，但我们最终关心的可能是代码正确率、数学推理、阅读理解、特定领域判断以及服务成本。评估是另一个有明确类型和实验协议的系统。

## 44.1 把评价对象定义清楚

```java title="cs336/EvaluationTask.java"
record ExampleId(String value) {}
record EvaluationExample(ExampleId id,TokenSequence prompt,String answer) {}
record ModelResponse(String text,List<TokenId> tokens) {}
interface Evaluator {
    EvaluationScore score(EvaluationExample example,ModelResponse response);
}
record EvaluationScore(double value,String explanation) {}
```

训练 Loss 衡量训练数据的条件概率；Validation Loss 衡量保留分布上的预测。任务评估则需要确定 prompt、解析、采样、评分和聚合规则。四者都应该版本化。

## 44.2 NLL 与 Perplexity 的正确聚合

```java title="cs336/LikelihoodSummary.java"
record LikelihoodSummary(double totalNll,long validTokens) {
    double meanNll() { return totalNll/validTokens; }
    double perplexity() { return Math.exp(meanNll()); }
}
```

先加总每个有效 Token 的 NLL，再除以 Token 数。不能直接平均不同长度样本的 PPL。评估模式下关闭 Dropout，不做梯度更新，排除 padding，确保同一 tokenization 与文档边界策略。

不同 tokenizer 的 NLL/token 不可直接比较。对相同原始文本使用 bits per byte：

```java
double bitsPerByte(double totalNll,long utf8Bytes) {
    return totalNll/(Math.log(2)*utf8Bytes);
}
```

这可以缓解 Token 粒度不同的问题，但必须统一计分边界（是否预测 BOS/EOS 等），且不能将不同原始评估语料直接比较。

## 44.3 Multiple Choice：比较整段答案的概率

```java
double answerScore(TokenSequence prompt,TokenSequence option) {
    return model.conditionalLogProbability(prompt,option);
}
```

条件 log probability 是答案各 Token 对应条件对数概率之和。直接比较时可能偏向短答案；按 Token 长度归一化会改变目标，必须预先规定。也可按标签 A/B/C/D 预测，但 label mapping、空格和 tokenizer 会影响分数。选择题基准要固定模板、few-shot 示例与选项顺序，或对顺序随机化后报告均值。

## 44.4 Open-ended：生成和评分分离

```java
interface AnswerExtractor { Optional<String> extract(String completion); }
interface AnswerVerifier { boolean correct(String predicted,String expected); }
```

生成文本后，通过独立 extractor 提取答案，再由 verifier 判断。数学可使用等价表达式验证；代码可使用沙箱和单元测试。格式解析失败应按照声明规则计为错误或单独报告，不能事后只排除失败样本。

LLM-as-a-judge 适合某些开放题，但要评估评分一致性、位置偏差、冗长偏差、模型偏好与 prompt 注入影响。评分器输入的候选文本是不可信数据，不能执行其中的指令。可以用人工标注子集进行校准和复核。

## 44.5 pass@k 与采样预算

对于一道有确定验证器的代码/数学题，若独立采样 n 个答案，其中 c 个通过，从这 n 个答案中不放回抽 k 个，至少有一个正确的概率估计为：

```java title="cs336/PassAtK.java"
static double passAtK(int n,int c,int k) {
    if (n<1 || c<0 || c>n || k<1 || k>n)
        throw new IllegalArgumentException();
    if (n-c<k) return 1.0;
    double none=1.0;
    for (int i=0;i<k;i++) none*=(double)(n-c-i)/(n-i);
    return 1-none;
}
```

n=10、c=2、k=3，结果约 0.5333。跨题报告时先按题计算再平均；采样配置、最大输出长度及验证器相同才有意义。pass@k 衡量存在一个正确解的概率，不代表真实系统知道该选哪一个，也不能与 pass@1 在不说明采样成本的情况下直接比较。

## 44.6 统计误差不能忽略

100 题中模型 A 答对 60 题，模型 B 答对 63 题，不能直接推断 B 稳定更强。简单独立 Bernoulli 假设下，A 的比例标准误约 sqrt(0.6×0.4/100)=0.049。两个模型同题评估应使用配对差异，而不是假设两组独立。

```java
record PairedOutcome(ExampleId id,double baseline,double experiment) {}
double meanImprovement(List<PairedOutcome> outcomes) {
    return outcomes.stream().mapToDouble(o -> o.experiment()-o.baseline())
        .average().orElseThrow();
}
```

可按题或独立文档 cluster bootstrap，计算差值置信区间；训练 seed 不同的 run 也需要独立复现。大量尝试后选最好的一次会带来选择偏差，保留最终测试集，不在上面反复挑超参数。

## 44.7 Ablation 的原则

```java title="cs336/AblationSpec.java"
record AblationSpec(String baselineHash,String changedComponent,
    String changeDescription,long computeBudget, List<Long> seeds) {}
```

一次只改变要研究的机制，控制其他变量。如果换架构同时增加参数和训练 FLOPs，就不能把提升全部归因于架构。根据问题选择固定参数、固定 FLOPs、固定墙钟时间或固定推理成本；这些比较口径回答不同问题，应明确说明。

```data title="示意消融（非实测）"
实验 | NLL | Params M | 实际模型 FLOPs
Baseline | 3.20 | 50 | 6e16
新激活 | 3.18 | 50 | 6e16
宽 FFN | 3.10 | 65 | 7.8e16
```

前两行更适合回答等预算架构差异；第三行有更多资源，不能直接作为单独架构优越的证据。

## 44.8 模型发布前的 Evaluation Report

```java
record EvaluationReport(String checkpointHash,String datasetHash,
    String promptTemplateHash,String inferenceConfigHash,
    Map<String,Double> metrics,Map<String,Double> resourceMetrics) {}
```

应包含任务结果、置信区间或复现波动、不同领域表现、泄漏检查、推理耗时、失败案例与适用限制。原始响应和评分应能追溯到确切版本，且遵循数据隐私要求。

下一卷：预训练完成后，如何用 SFT 和强化学习改变模型的条件生成策略？

---
title: 'Loss 下降，不等于任务已经解决'
subtitle: 'Evaluation、污染控制与消融实验'
description: '区分概率评估、任务评测、统计显著性与受控消融，建立可复现的模型评估协议与发布报告。'
---

预训练阶段只优化一个目标：预测下一个 Token 的概率。但模型真正推向实际应用时，我们关心的往往是代码能不能通过单元测试、数学推理对不对、阅读理解准不准，以及单次服务的推理成本高不高。

Loss 一路往下掉，并不自动意味着这些能力全部达标。评估本身就是一套需要严格类型约束和实验协议的独立系统。

## 44.1 把评价对象定义清楚

先区分开评估链条上的三个角色：题目、模型响应以及打分器。

```java title="cs336/EvaluationTask.java"
record ExampleId(String value) {
}

record EvaluationExample(ExampleId id, TokenSequence prompt, String answer) {
}

record ModelResponse(String text, List<TokenId> tokens) {
}

interface Evaluator {
    EvaluationScore score(EvaluationExample example, ModelResponse response);
}

record EvaluationScore(double value, String explanation) {
}
```

这里有三个概念很容易被混为一谈：

- **Training Loss** 衡量模型在训练语料上的条件概率拟合程度；
- **Validation Loss** 衡量模型在同分布保留集上的泛化预测能力；
- **任务评估（Task Evaluation）** 则必须把提示词模板（Prompt）、答案抽取解析、采样配置、评分规则以及汇总方式全部固定下来——这四项缺一不可，且都应当纳入版本管理。

## 44.2 NLL 与 Perplexity 的正确聚合

先看概率层面的基础指标：负对数似然（NLL）与困惑度（Perplexity）。

```java title="cs336/LikelihoodSummary.java"
record LikelihoodSummary(double totalNll, long validTokens) {

    double meanNll() {
        return totalNll / validTokens;
    }

    double perplexity() {
        return Math.exp(meanNll());
    }
}
```

计算整套验证集的困惑度时，**必须先把所有有效 Token 的 NLL 加总，再除以总有效 Token 数，最后取一次指数**。千万不能先对每条长短不一的样本各自算出 Perplexity，再把这些 Perplexity 直接取算数平均——那样会给短文档赋予过高的权重。同时要确认评测模式已经关闭 Dropout、不做梯度更新、排除了 `PAD` 位置，并保证对比模型之间采用完全一致的分词与文档边界切分策略。

如果两个模型连 Tokenizer 都不一样，Token 粒度的 NLL 和 Perplexity 就根本无法直接横向比较。此时可以把同一份原始文本上的总 NLL 折算成 **bits per byte**：

```java
double bitsPerByte(double totalNll, long utf8Bytes) {
    return totalNll / (Math.log(2) * utf8Bytes);
}
```

把底数换成 2 并按原始 UTF-8 字节数归一化，能有效抹平不同词表切分粒度带来的假象。但要注意两项前提：所有模型在计分边界（例如是否把 `BOS`/`EOS` 计入损失）上必须统一，而且绝不能拿两套不同的原始评估语料去直接比较 bits per byte。

## 44.3 Multiple Choice：比较整段答案的概率

对于给定题干和若干候选选项的选择题，常见评测方式是直接让模型计算每个完整选项接在 `prompt` 后面的条件对数概率：

```java
double answerScore(TokenSequence prompt, TokenSequence option) {
    return model.conditionalLogProbability(prompt, option);
}
```

这个 `conditionalLogProbability` 等于候选答案里每个 Token 的条件对数概率之和。写评测代码时，有两个细节最容易暗中扭曲排名：

- **长度偏差**：把一堆小于 `1` 的概率相乘（或把一堆负对数概率相加），Token 数越长的选项总分天然越吃亏。如果改按选项 Token 长度做归一化，实际上改变了打分目标，必须在评测协议里提前规定清楚。
- **选项标签敏感性**：另一种做法是把所有选项拼进 prompt，直接比较模型输出单个标签 `A`/`B`/`C`/`D` 的概率。但这种测法对选项标签映射、前导空格以及 Tokenizer 怎么切分空格极其敏感。

因此，选择题基准测试必须严格固定提示词模板、few-shot 示例以及选项排列顺序——或者干脆把选项顺序轮换排列后报告平均表现，避免模型只是碰巧偏爱选「C」。

## 44.4 Open-ended：生成和评分分离

对于数学解答、代码编写这类开放生成题，绝不能把「模型生成回答」和「判断回答对不对」混进同一坨代码里，而应该把抽取和验证拆成两个清晰接口：

```java
interface AnswerExtractor {
    Optional<String> extract(String completion);
}

interface AnswerVerifier {
    boolean correct(String predicted, String expected);
}
```

模型完成自由生成后，先由独立的 `AnswerExtractor` 从大段思考过程里抽取出最终答案，再交给 `AnswerVerifier` 判定正误（例如数学题做符号等价化简验证，代码题放进隔离沙箱跑单元测试）。特别注意一条实验纪律：**如果某条样本因为格式乱了导致 `extract` 返回空，必须按事先声明的规则直接计为错误，或单独统计格式失败率**——绝不能在跑完评测后，把解析失败的样本悄悄剔除出分母！

有些开放问答实在没有确定性程序验证器，工程上会用 **LLM-as-a-judge**（让更强的裁判模型打分）。用裁判模型时必须格外小心几类已知偏差：评分一致性、位置偏差（偏爱排在前面的答案）、冗长偏差（偏爱写得长的答案）、自我偏好（偏爱同家族模型文风）以及提示词注入风险。记住，喂给裁判模型的候选文本属于不可信外部输入，绝不能让裁判去执行文本里夹带的指令；最稳妥的做法是抽样一部分人工标注子集，定期校准和复核裁判的打分偏移。

## 44.5 pass@k 与采样预算

对于带有确定性验证器的代码或数学题，我们常想知道：如果允许模型独立采样 `k` 次，至少有一次答对的概率是多少？

直接只采 `k` 次算通过率，方差会非常大。更稳健的无偏估计做法是：每道题先独立采样 `n` 个候选答案（`n >= k`），统计其中通过验证器的数量 `c`，然后计算从这 `n` 个样本里不放回抽取 `k` 个时「至少命中 1 个正确答案」的概率：

```java title="cs336/PassAtK.java"
static double passAtK(int n, int c, int k) {
    if (n < 1 || c < 0 || c > n || k < 1 || k > n) {
        throw new IllegalArgumentException();
    }
    if (n - c < k) {
        return 1.0;
    }
    double none = 1.0;
    for (int i = 0; i < k; i++) {
        none *= (double) (n - c - i) / (n - i);
    }
    return 1 - none;
}
```

注意代码里特意用连乘 `(n - c - i) / (n - i)` 计算全错概率 `none`，而不是按组合数定义直接算阶乘 `C(n - c, k) / C(n, k)`——那样 `n` 稍微大一点就会立刻触发整数或浮点阶乘溢出。

代入具体数字验算一下：`n = 10`、`c = 2`、`k = 3` 时，`none = (8/10) × (7/9) × (6/8) = 7/15`，因此 `pass@3 = 1 - 7/15 ≈ 0.5333`。

汇报结果时，需要先按题算出每道题的 `pass@k`，再对全部题目求平均；同时只有采样参数、最大生成长度以及验证器完全相同时，对比才有意义。还要清醒区分一件事：`pass@k` 衡量的只是「`k` 次尝试里存在一个正解」的上限潜力，并不代表真实线上系统知道该挑出哪一个——绝不能在不说明采样预算的情况下，拿 `pass@k` 去和单次采样的 `pass@1` 混为一谈。

## 44.6 统计误差不能忽略

跑完 100 道测试题，模型 A 答对 60 题，模型 B 答对 63 题。能直接发公告说「B 稳定强于 A」吗？

算一算统计误差就知道了。在最简单的独立伯努利假设下，模型 A 这 60% 正确率的比例标准误大约是 `sqrt(0.6 × 0.4 / 100) = 0.049`——也就是将近 5 个百分点的波动！只差 3 道题，完全可能只是随机波动。

更重要的是，当两个模型跑在**完全同一套测试题**上时，应该用配对差异（Paired Difference）来衡量真实提升，而不是把两组成绩当成互不相关的独立样本：

```java
record PairedOutcome(ExampleId id, double baseline, double experiment) {
}

double meanImprovement(List<PairedOutcome> outcomes) {
    return outcomes.stream()
            .mapToDouble(o -> o.experiment() - o.baseline())
            .average()
            .orElseThrow();
}
```

若要给这个差值加上严谨的置信区间，可以按题目或独立文档做 **Cluster Bootstrap**（聚类重抽样），避免把同一篇长文派生出的多道相关题目当成独立样本；训练阶段使用了不同随机种子的模型，同样需要多次独立复现。

最后防住一个学术与工程里都极常见的隐性作弊：**选择偏差（Selection Bias）**。试了 20 组超参数后挑出验证分最高的那一个，它的分数已经不再无偏。务必锁死一份最终测试集，绝不在上面反复挑超参数。

## 44.7 Ablation 的原则

想验证某个新架构或新训练技巧到底有没有用，唯一的办法是做严格受控的消融实验（Ablation Study）：

```java title="cs336/AblationSpec.java"
record AblationSpec(
        String baselineHash,
        String changedComponent,
        String changeDescription,
        long computeBudget,
        List<Long> seeds) {
}
```

消融的第一原则是**每次只改变要研究的那个机制，死死锁住其他所有变量**。如果换了一种新模块的同时，顺带把参数量和训练 FLOPs 也拉高了一截，那么分数涨了，你根本分不清功劳归架构设计还是归多出来的算力。

根据你想回答的工程问题，必须在实验前明确选定一种对齐口径——固定参数量（Iso-parameter）、固定训练 FLOPs（Iso-FLOPs）、固定墙钟时间，还是固定推理成本——并在报告里写明。不同口径回答的是完全不同的问题：

```data title="示意消融（非实测）"
实验 | NLL | Params M | 实际模型 FLOPs
Baseline | 3.20 | 50 | 6e16
新激活 | 3.18 | 50 | 6e16
宽 FFN | 3.10 | 65 | 7.8e16
```

看这张表：前两行参数量与 FLOPs 完全一致，足以用来回答「新激活函数在等预算下有没有收益」；而第三行虽然 NLL 最低，但它多用了 30% 的参数与算力，绝不能直接拿来当作「宽 FFN 架构本身更优越」的单独证据。

## 44.8 模型发布前的 Evaluation Report

在模型最终交付或发布前，所有零散的测试脚本和指标都应当收敛成一份可追溯的评估报告：

```java
record EvaluationReport(
        String checkpointHash,
        String datasetHash,
        String promptTemplateHash,
        String inferenceConfigHash,
        Map<String, Double> metrics,
        Map<String, Double> resourceMetrics) {
}
```

一份负责任的评估报告，除了各项基准分数，还应当包括置信区间或多次复现波动范围、分领域拆解表现、防污染泄漏审计结论、实际推理延迟与显存占用、典型失败案例分析以及明确的适用边界限制。同时，所有原始生成响应和逐题评分记录都应该能追溯到确切的哈希版本，并在留存与共享时严格遵守数据隐私规范。

下一卷：预训练与数据工程到这里全部就绪，模型已经具备了强大的续写能力。但续写不等于听话回答问题——下一卷我们要进入后训练（Post-training），看看如何用 SFT 和强化学习把一个「续写机器」真正对齐成能解决复杂任务的助手。

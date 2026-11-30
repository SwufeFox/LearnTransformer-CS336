---
title: 错开一位，就是监督信号：用强类型 Java 重讲 CS336（十九）
description: 训练不必等模型生成，因为答案本来就在输入的下一个位置。一次前向给整条序列的每个位置都出预测，靠 Causal Mask 保证过去看不见未来。顺带算一下 8192 个 Token 的 Logits 有多大。
date: 2026-12-18
category: CS336
tags:
  - Java
  - CS336
  - TeacherForcing
  - 训练
---

我们已经构建了完整的 Transformer 前向架构。

但训练语言模型时有个问题值得研究：生成文本必须逐个 Token，为什么训练能同时处理几千个？

这是训练与推理之间最重要的区别之一。

## 第十九课：Teacher Forcing 与 Training Batch

### 19.1 自回归生成的问题

回忆第一课的生成代码：

```java
while (!finished) {

    ProbabilityDistribution distribution = model.predict(context);

    TokenId next = distribution.sample();

    context = context.append(next);
}
```

每次计算都依赖上一次生成的结果。

假设要生成四个 Token：

| 步骤 | 上下文 | 新生成 |
| --- | --- | --- |
| 1 | `[BOS]` | 我 |
| 2 | `[BOS] 我` | 喜欢 |
| 3 | `[BOS] 我 喜欢` | 狐狸 |
| 4 | `[BOS] 我 喜欢 狐狸` | `[EOS]` |

`[BOS]` 表示序列开始，`[EOS]` 表示序列结束。

这个过程有严格的时间依赖：在生成「我」之前，无法确定下一轮的输入是什么。

但训练时，我们已经知道完整的正确答案。

### 19.2 Teacher Forcing

假设训练语料是：

```text
[BOS] 我 喜欢 狐狸 [EOS]
```

我们不需要模型真的生成「我」，再用生成的结果去预测「喜欢」。

因为训练数据已经告诉我们正确的前缀是什么：

```java
TrainingExample a = new TrainingExample(tokenize("[BOS]"), tokenId("我"));

TrainingExample b = new TrainingExample(tokenize("[BOS] 我"), tokenId("喜欢"));

TrainingExample c = new TrainingExample(tokenize("[BOS] 我 喜欢"), tokenId("狐狸"));
```

无论模型在第一个样本里预测了什么，第二个样本依然使用真实的「我」作为输入。

这就是 Teacher Forcing（教师强制）：训练时用真实历史，而不是模型自己生成的历史。

它同时也解释了为什么训练能并行——输入不依赖模型输出，那条串行的因果链在训练时被直接切断了。

### 19.3 将多个训练任务合并

分别计算上面三个样本，存在大量重复计算：

```java
model.predict(tokenize("[BOS]"));

model.predict(tokenize("[BOS] 我"));

model.predict(tokenize("[BOS] 我 喜欢"));
```

每次都重新处理相同的前缀。

但 Transformer 本来就能为序列中的每个位置产出 HiddenState。

所以定义一个只为训练存在的接口：

```java title="cs336/TrainableLanguageModel.java"
public interface TrainableLanguageModel {

    SequenceLogits forward(TokenSequence input);
}
```

它不再只返回最后一个位置的预测，而是返回所有位置的预测：

```java
TokenSequence input = tokenize("[BOS] 我 喜欢 狐狸");

SequenceLogits output = model.forward(input);
```

一次 forward 完成四个预测任务。

输入里的每个位置对应的目标，就是它右边那一个 Token——那张错位图在 19.4。

### 19.4 Shifted Targets：错位目标

现在正式定义训练数据结构：

```java title="cs336/TrainingSequence.java"
public record TrainingSequence(TokenSequence input, TokenSequence target) {

    public TrainingSequence {
        if (input.tokens().size() != target.tokens().size()) {
            throw new IllegalArgumentException(
                    "输入与目标长度不一致：" + input.tokens().size()
                            + " vs " + target.tokens().size());
        }
    }
}
```

构造训练数据的过程很简单：

```java title="cs336/Dataset.java"
TrainingSequence prepare(TokenSequence sequence) {

    List<TokenId> tokens = sequence.tokens();

    int length = tokens.size();

    if (length < 2) {
        throw new IllegalArgumentException("序列至少要 2 个 Token，实际 " + length);
    }

    return new TrainingSequence(
            new TokenSequence(List.copyOf(tokens.subList(0, length - 1))),
            new TokenSequence(List.copyOf(tokens.subList(1, length))));
}
```

也就是把原始序列错开一个位置：

```sketch title="去掉最后一个做输入，去掉第一个做目标" note="同一份语料，同一份 Token，只错开一格。"
<svg viewBox="0 0 704 240">
  <rect class="panel" x="0" y="0" width="704" height="240" rx="10"/>
  <text class="caps" x="24" y="30">SHIFT BY ONE</text>
  <g class="node plain"><rect x="24" y="50" width="70" height="36" rx="3"/><text class="mid" x="59" y="73">BOS</text></g>
  <g class="node plain"><rect x="104" y="50" width="70" height="36" rx="3"/><text class="mid" x="139" y="73">我</text></g>
  <g class="node plain"><rect x="184" y="50" width="70" height="36" rx="3"/><text class="mid" x="219" y="73">喜欢</text></g>
  <g class="node plain"><rect x="264" y="50" width="70" height="36" rx="3"/><text class="mid" x="299" y="73">狐狸</text></g>
  <g class="node plain"><rect x="344" y="50" width="70" height="36" rx="3"/><text class="mid" x="379" y="73">EOS</text></g>
  <text class="small" x="430" y="73">原始语料</text>
  <g class="node blue"><rect x="24" y="110" width="70" height="36" rx="3"/><text class="mid" x="59" y="133">BOS</text></g>
  <g class="node blue"><rect x="104" y="110" width="70" height="36" rx="3"/><text class="mid" x="139" y="133">我</text></g>
  <g class="node blue"><rect x="184" y="110" width="70" height="36" rx="3"/><text class="mid" x="219" y="133">喜欢</text></g>
  <g class="node blue"><rect x="264" y="110" width="70" height="36" rx="3"/><text class="mid" x="299" y="133">狐狸</text></g>
  <text class="small" x="430" y="133">Input</text>
  <g class="node teal"><rect x="104" y="170" width="70" height="36" rx="3"/><text class="mid" x="139" y="193">我</text></g>
  <g class="node teal"><rect x="184" y="170" width="70" height="36" rx="3"/><text class="mid" x="219" y="193">喜欢</text></g>
  <g class="node teal"><rect x="264" y="170" width="70" height="36" rx="3"/><text class="mid" x="299" y="193">狐狸</text></g>
  <g class="node teal"><rect x="344" y="170" width="70" height="36" rx="3"/><text class="mid" x="379" y="193">EOS</text></g>
  <text class="small" x="430" y="193">Target</text>
  <path class="edge dash" d="M59 150 L134 166" marker-end="url(#arrow)"/>
  <text class="small" x="24" y="228">第 i 个位置读 BOS..第 i 个 Token，目标是第 i+1 个。</text>
</svg>
```

这就是语言模型预训练数据最基本的组织方式。

不需要人工标注分类结果，也不需要人工为每句话编写答案——文本自身就是监督信号。

这叫 Self-Supervised Learning（自监督学习）。

### 19.5 为什么这不会导致答案泄漏？

仔细观察刚才的 Input：

```text
BOS 我 喜欢 狐狸
```

模型预测「喜欢」的时候，「喜欢」本身已经在输入序列里了。

如果不加任何限制，模型完全可以直接复制后一个 Token，而不必学习语言规律。

所以 Causal Mask 不只是 Attention 的一个可选组件，它是自回归训练目标成立的前提条件。

```java
Tensor scores = q.matmul(k.transpose(-2, -1));

scores = scores.add(causalMask).softmax(-1);
```

对于任意位置，只有它自己和之前的 Token 能参与其隐藏表示的计算：

| 预测位置 | 可读上下文 | 目标 |
| --- | --- | --- |
| 1 | `BOS` | 我 |
| 2 | `BOS` 我 | 喜欢 |
| 3 | `BOS` 我 喜欢 | 狐狸 |
| 4 | `BOS` 我 喜欢 狐狸 | `EOS` |

所有位置被同时送进模型，但未来信息无法通过 Attention 传回过去。

每行都比上一行多一个 Token，这就是「因果」在训练时的具体形状。

### 19.6 Batch：批量训练

刚才只用了一条训练序列。为了充分利用 GPU，通常同时处理多条：

```java title="cs336/TrainingBatch.java"
public record TrainingBatch(TokenIdTensor input, TokenIdTensor target) {
}

public record TokenIdTensor(Shape shape, int[] data) {
}
```

这里特意用 `int[]` 而不是 `float[]`：TokenId 是离散标识符，不是连续数值。

假设训练 Batch 包含三条序列：

```java
int[][] input = {
    {0, 1, 2, 3},
    {0, 4, 2, 5},
    {0, 6, 7, 8}
};

int[][] target = {
    {1, 2, 3, 9},
    {4, 2, 5, 9},
    {6, 7, 8, 9}
};
```

两者 Shape 相同：

```java
Shape.of(3, 4);

// BatchSize = 3
// SequenceLength = 4
```

一次 forward 完成 12 个预测任务。

如果词表大小为 32000：

```java
SequenceLogits logits = model.forward(batch.input());

// Shape(3, 4, 32000)
```

每个位置都对应整个词表上的预测分数。

### 19.7 如何计算整个 Batch 的 Loss？

```java title="cs336/BatchLossFunction.java"
public record BatchLogits(Tensor scores) {
}

public interface BatchLossFunction {

    double compute(BatchLogits prediction, TokenIdTensor target);
}
```

基本实现：

```java title="cs336/CrossEntropyLoss.java"
public double compute(BatchLogits prediction, TokenIdTensor target) {

    int batchSize = target.shape().size(0);
    int sequenceLength = target.shape().size(1);

    double totalLoss = 0.0;

    for (int b = 0; b < batchSize; b++) {
        for (int t = 0; t < sequenceLength; t++) {

            TokenLogits logits = prediction.at(b, t);

            TokenId correct = target.get(b, t);

            totalLoss += crossEntropy(logits, correct);
        }
    }

    return totalLoss / ((long) batchSize * sequenceLength);
}
```

这里假设所有位置都是有效目标。如果存在 Padding，必须排除对应位置，并按有效 Token 数量求平均，否则 Loss 会被沉默地稀释。

最终把几千个预测任务汇总成一个标量，再对它反向传播。

### 19.8 BatchSize 与 SequenceLength

这两个参数都影响训练规模，但语义完全不同：

```java title="cs336/TrainingConfig.java"
public record TrainingConfig(int batchSize, int sequenceLength) {

    public long tokensPerBatch() {
        return (long) batchSize * sequenceLength;
    }
}
```

```stats title="BatchSize 8 × SequenceLength 1024" meta="词表 32,000" note="只算输出 Logits，不含权重、Attention、梯度或优化器状态。"
## 规模
每 Batch 预测任务 | 8,192 | Tokens
Logits 元素 | 262,144,000 | 8192 × 32,000
## 显存
BF16 Logits | 500 MiB | 0.488 GiB
```

注意以下两个配置：

| 配置 | BatchSize | SequenceLength | Tokens |
| --- | --- | --- | --- |
| A | 32 | 256 | 8192 |
| B | 2 | 4096 | 8192 |

Token 总数完全相同，但它们并不等价。

配置 A 提供更多独立的短序列；配置 B 提供更长的上下文，并带来更高的 Attention 计算开销——第十三课那张平方表就是答案。

这已经开始涉及 CS336 的核心问题：在固定的计算预算下怎么组织训练。

### 19.9 目前的训练流程

```java
TrainingBatch batch = dataLoader.next();

BatchLogits logits = model.forward(batch.input());

Loss loss = crossEntropy.forward(logits, batch.target());

loss.backward();

optimizer.step();

optimizer.zeroGrad();
```

```mermaid title="一个训练步" note="这六行就是现代语言模型训练的骨架，往后的所有优化都发生在其中某一步内部。"
flowchart TD
  A["dataLoader.next() → TrainingBatch"] --> B["model.forward → BatchLogits"]
  B --> C["crossEntropy → 标量 Loss"]
  C --> D["loss.backward()"]
  D --> E["optimizer.step()"]
  E --> F["optimizer.zeroGrad()"]
  F -.->|"下一个 batch"| A
```

这里用的是概念性的强类型 Java API，还没实现完整的数据加载器和张量自动微分后端。

但其中的 `optimizer.step()` 仍然是个黑盒。

我们只学过最简单的梯度下降：

```java
parameter -= learningRate * gradient;
```

实际 LLM 通常不直接用这个方法。

下一课：SGD、Momentum、Adam 与 AdamW。

从最朴素的更新规则出发，推导优化器为什么要保存历史梯度，以及训练一个模型为什么需要远超权重本身的显存。
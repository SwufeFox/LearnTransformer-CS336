---
title: 用 HashMap 训练一个语言模型：用强类型 Java 重讲 CS336（二）
description: 不碰梯度、不碰 GPU、不碰反向传播，只用计数和除法训练一个 Bigram 模型。然后看它在「猫喜欢吃鱼」和「牛喜欢吃草」面前怎样一句话都说不出来。
date: 2026-12-01
category: CS336
tags:
  - Java
  - CS336
  - 语言模型
  - N-Gram
---

上一课只定了契约：`TokenSequence` 进，`ProbabilityDistribution` 出。

这一课把 `predict` 真正实现出来，用的是整门课里最原始、也最诚实的办法——数数。

## 第二课：不使用神经网络的语言模型

最原始的统计语言模型：Bigram Model（二元语言模型）。

### 2.1 如何从数据中学习？

假设全部训练语料只有三句话：

```text
我 喜欢 苹果
我 喜欢 香蕉
我 喜欢 苹果
```

统计每个 Token 后面出现过什么：

| 当前 Token | 下一 Token | 出现次数 |
| --- | --- | --- |
| 我 | 喜欢 | 3 |
| 喜欢 | 苹果 | 2 |
| 喜欢 | 香蕉 | 1 |

定义一个数据结构，用来保存这些统计结果：

```java title="cs336/Bigram.java"
public record Bigram(TokenId previous, TokenId next) {
}
```

再定义模型：

```java title="cs336/BigramModel.java"
public class BigramModel implements LanguageModel {

    private final Map<Bigram, Long> counts = new HashMap<>();
}
```

此时 `counts` 就是模型的全部知识。它相当于神经网络里的参数，只不过我们用离散的计数来存储。

### 2.2 训练 Training

训练过程只是遍历语料，统计相邻 Token 的出现次数：

```java title="cs336/BigramModel.java"
public void train(TokenSequence sequence) {
    List<TokenId> tokens = sequence.tokens();

    for (int i = 0; i < tokens.size() - 1; i++) {

        Bigram pair = new Bigram(
                tokens.get(i),
                tokens.get(i + 1));

        counts.merge(pair, 1L, Long::sum);
    }
}
```

至此，我们已经拥有了一个可以从数据中学习的模型。

没有梯度，没有 GPU，没有反向传播。训练的本质是：根据观测数据更新模型内部状态。

### 2.3 从计数转换为概率

上一课留下的 `predict` 现在可以填了。它只做一件事：把最后那个 Token 对应的计数行，换算成概率。

```java title="cs336/BigramModel.java"
@Override
public ProbabilityDistribution predict(TokenSequence context) {
    TokenId last = context.tokens().getLast();

    Map<TokenId, Long> row = countsFor(last); // 只看以 last 开头的 Bigram
    long total = row.values().stream().mapToLong(Long::longValue).sum();

    if (total == 0) {
        return ProbabilityDistribution.uniform(); // 后面没出现过：只能均匀猜
    }

    return new MleDistribution(row, total);
}
```

`MleDistribution` 只是把 `Map` 包一层，实现上一课那三个方法，真正的内容还是除法。

给定「喜欢」，我们观察到：

```java
苹果 -> 2
香蕉 -> 1
```

将出现次数除以总次数：

```java
long total = 2L + 1L;

double appleProbability = 2.0 / total;
double bananaProbability = 1.0 / total;
```

得到 $P(\text{下一个 Token} \mid \text{喜欢})$：

```data title="「喜欢」之后的下一个 Token" bars="概率" mark="苹果" note="两项相加等于 1.00。这里的概率就是频率，没有任何平滑。"
下一个 Token | 概率
苹果 | 0.6667
香蕉 | 0.3333
```

这种用观测频率估计概率的方法，叫最大似然估计（MLE，Maximum Likelihood Estimation）。

它在这三句话上的表现无懈可击——因为这三句话就是它的全部世界。稍后我们会证明，为什么这个估计是最优的。

### 2.4 Bigram 的致命缺陷

为了往下讲，先把词表扩到包含猫、牛、鱼、草。现在有两个输入：

```java title="cs336/Demo.java"
TokenSequence contextA = tokenize("猫 喜欢 吃");
TokenSequence contextB = tokenize("牛 喜欢 吃");
```

由于 Bigram 只读取最后一个 Token：

```java
TokenId last = context.tokens().getLast();
```

所以：

```java
model.predict(contextA);
model.predict(contextB);
```

必然返回相同的概率分布。

```mermaid title="两条不同的上下文，在 Bigram 眼里是同一个键" note="信息在进模型之前就已经丢了。"
flowchart LR
  A["猫 喜欢 吃"] --> C["最后一个 Token：吃"]
  B["牛 喜欢 吃"] --> C
  C --> D["counts 里查到同一行"]
  D --> E["同一个 ProbabilityDistribution"]
```

虽然猫喜欢吃鱼、牛喜欢吃草，但模型根本无法利用这些信息。

顺着这个方向可以扩展成 Trigram、Fourgram，乃至 N-Gram：

```java title="cs336/NGram.java"
public record NGram(List<TokenId> context, TokenId next) {
}
```

但新的问题立刻出现：状态空间爆炸。假设词表大小为 32,000：

| 上下文长度 | 理论上可能的上下文数量 |
| --- | --- |
| 1 | 32,000 |
| 2 | 10.24 亿 |
| 3 | 32.768 万亿 |
| 4 | 1,048,576 万亿 |

即使换成稀疏的 `HashMap`、只存真正出现过的组合，模型也没法处理从未见过的搭配。语料里没有「牛 喜欢 吃」，它就永远猜不到「草」。

### 2.5 我们真正需要什么？

考虑以下两个句子：

```text
我喜欢吃苹果
我爱吃苹果
```

对于 `HashMap` 而言：

```java
tokenize("喜欢").equals(tokenize("爱"));
// false
```

它们是完全不同的键，彼此之间不存在相似程度。

但对于人来说，「喜欢」与「爱」明显有语义联系。我们希望模型能把一个上下文里学到的知识，迁移到另一个相似的上下文。

这叫做泛化（Generalization）。

于是我们需要一种新的数据结构：不再把 Token 仅仅当成离散 ID，而是映射到具有连续空间结构的对象。

```java title="cs336/Embedding.java"
public interface Embedding {

    float[] encode(TokenId token);
}
```

这就是 Embedding 的起点。

下一课，我们先理解向量、距离、点积与连续表示，再推导为什么这些东西能让模型产生泛化能力。暂时不碰 Transformer。
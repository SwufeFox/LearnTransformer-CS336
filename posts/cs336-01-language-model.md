---
title: 语言模型只是一个接口：用强类型 Java 重讲 CS336（一）
description: 不谈神经网络、不谈 Transformer、不谈 GPU，先给语言模型写一个类型签名——TokenSequence 进，概率分布出。CS336 的第一课，在 Java 里只有一个方法。
date: 2026-12-01
category: CS336
tags:
  - Java
  - CS336
  - 语言模型
  - 强类型
---

这个系列把 Stanford [CS336](https://cs336.stanford.edu/)（Language Modeling from Scratch）从头讲一遍，但换一种语言。
课程默认用 Python 和 PyTorch，我这里统一用 Java 21：强类型接口、record、不可变数据结构，让编译器替我们盯着形状和单位。

一次只推进一个核心概念。数学公式只在真的需要的时候出现，不会突然冒出一串没有定义域的字母。

## 第一课：定义语言模型

### 1.1 语言模型的类型签名

先不考虑神经网络、Transformer、GPU，甚至不考虑怎么训练。

先定义语言模型究竟是个什么东西。

```java title="cs336/LanguageModel.java"
public interface LanguageModel {
    ProbabilityDistribution predict(TokenSequence context);
}
```

一个语言模型：

- 输入：一段 Token 序列。
- 输出：下一个 Token 的概率分布。

仅此而已。整个系列里，这是唯一不能改的契约——后面所有的实现都只是在填这个方法。

### 1.2 Token

```java title="cs336/TokenId.java"
public record TokenId(int value) {
}
```

`TokenId` 是词表中某个元素的编号。为了讲得动，先假设有一个极小的词表：

| TokenId | 内容 |
| --- | --- |
| 0 | 我 |
| 1 | 喜欢 |
| 2 | 吃 |
| 3 | 苹果 |
| 4 | 香蕉 |
| 5 | 狐狸 |

那么「我喜欢吃」可以表示为：

```java title="cs336/TokenSequence.java"
public record TokenSequence(List<TokenId> tokens) {
}

TokenSequence context = new TokenSequence(
        List.of(
                new TokenId(0),
                new TokenId(1),
                new TokenId(2)));
```

注意，`TokenId` 是一种标识符，而不是具有大小关系的数值。

`TokenId(5)` 并不比 `TokenId(1)` 更重要。就像数据库的主键一样：`int` 只是它的物理表示，不是它的语义。

顺手把这一点固定进类型里——序列不可变，追加返回新对象：

```java title="cs336/TokenSequence.java"
public record TokenSequence(List<TokenId> tokens) {

    public TokenSequence {
        tokens = List.copyOf(tokens); // 不可变，顺带拒绝 null 元素
    }

    public TokenSequence append(TokenId next) {
        var copy = new ArrayList<>(tokens);
        copy.add(next);
        return new TokenSequence(copy);
    }
}
```

这样 `context` 一旦存在就不会被谁偷偷改掉，`append` 之后拿到的一定是一个新值。后面做注意力、做批处理时，这个性质会省掉很多调试。

### 1.3 概率分布

接下来定义模型的返回类型。

```java title="cs336/ProbabilityDistribution.java"
public interface ProbabilityDistribution {

    double probabilityOf(TokenId token);

    TokenId argmax();

    TokenId sample();
}
```

这个类型上挂着两条数学约束：

```java title="cs336/ProbabilityDistribution.java"
// 每条概率都落在 [0, 1]
assert probability >= 0.0 && probability <= 1.0;

// 整个词表求和约等于 1
assert Math.abs(totalProbability - 1.0) < 1e-9;
```

现在调用我们的语言模型：

```java
ProbabilityDistribution result = model.predict(context);
```

假设输入是「我喜欢吃」，返回：

```data title="「我喜欢吃」之后的下一个 Token" bars="概率" mark="苹果" note="示意数值，六项相加等于 1.00。真实模型会在这个位置给出整个词表上的一项。"
下一个 Token | 概率
苹果 | 0.60
香蕉 | 0.30
狐狸 | 0.04
我 | 0.02
喜欢 | 0.02
吃 | 0.02
```

注意，模型并没有返回「苹果」。

它返回的是整个词表上的概率分布。这个区别是整门课的地基：模型回答的不是「下一个词是什么」，而是「下一个词是谁、各有多大可能」。

### 1.4 语言模型如何生成文字

有了概率分布之后，我们才能选择下一个 Token。

```java
TokenId next = result.argmax();
```

`argmax()` 永远选择概率最大的 Token，输出确定但容易重复；而：

```java
TokenId next = result.sample();
```

按概率随机抽样，同样的输入每次可能得到不同结果。两种策略在接口上都是合法调用——这正是把「模型」和「解码」分成两个类型的好处。

接着把新 Token 加入上下文，再调用一次模型：

```java title="cs336/Generation.java"
while (context.tokens().size() < maxLength) {
    ProbabilityDistribution distribution = model.predict(context);

    TokenId next = distribution.sample();

    context = context.append(next);
}
```

```mermaid title="自回归生成的一次循环" note="每一步只增加一个 Token，然后整段重新送进模型。"
flowchart LR
  A["context: TokenSequence"] --> B["model.predict(context)"]
  B --> C["ProbabilityDistribution"]
  C --> D["sample()"]
  D --> E["context.append(next)"]
  E -->|"size < maxLength"| A
```

这就是自回归生成（Autoregressive Generation）。

GPT 生成一篇一万字的文章，并不是一次性算出整篇文章，而是反复执行这个过程：一次一个 Token，每一步都重新看一遍前面所有的内容。

### 1.5 一个重要的抽象

目前我们完全没有规定 `LanguageModel` 的内部实现。

因此下面这些实现理论上都是合法的：

```java
class NGramModel implements LanguageModel { /* ... */ }

class RNNModel implements LanguageModel { /* ... */ }

class TransformerModel implements LanguageModel { /* ... */ }
```

它们都遵守同一个接口，只是计算概率分布的方式不同。

Transformer 不是语言模型的定义，而是语言模型的一种实现。

## 这一课到这里结束

已经定下来的东西：

- 模型是一个函数：`TokenSequence → ProbabilityDistribution`。
- `TokenId` 是标识符，不是可比较大小的数。
- 序列不可变，追加产生新值。
- 生成是循环调用「预测 + 抽样 + 追加」，不是一次吐出一整段。

还没碰的东西：怎么得到这个概率分布，怎么训练出参数，怎么在 GPU 上算得快。

下一课：先完全不用神经网络，只用 `HashMap` 和频率统计，实现一个真的能生成文本的语言模型。然后从它的缺陷出发，一步步推导为什么我们需要神经网络。
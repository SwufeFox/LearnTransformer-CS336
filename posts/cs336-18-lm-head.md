---
title: 同一张表，读一行和乘一遍：用强类型 Java 重讲 CS336（十八）
description: Embedding 和 LM Head 的 Shape 完全一样，所以可以是同一个参数对象——读一行得到向量，乘一遍得到分数。省下 16.38M 参数，顺带把输入和输出放进同一个表示空间。
date: 2026-12-17
category: CS336
tags:
  - Java
  - CS336
  - LM Head
  - WeightTying
---

现在 Transformer 的主体已经齐了：

```java
HiddenStates hidden = embedding.forward(tokens);

for (TransformerBlock block : blocks) {
    hidden = block.forward(hidden);
}

hidden = finalNorm.forward(hidden);
```

但它的输出仍然是隐藏向量，不是 Token 的概率分布。今天补上最后一个结构组件。

## 第十八课：LM Head 与 Weight Tying

### 18.1 从 HiddenState 回到 Token

回顾第一课的接口：

```java title="cs336/LanguageModel.java"
public interface LanguageModel {

    ProbabilityDistribution predict(TokenSequence context);
}
```

而 Transformer 主体的接口是：

```java title="cs336/Transformer.java"
public interface Transformer {

    HiddenStates forward(TokenSequence tokens);
}
```

假设模型配置为：

```java
int hiddenDim = 512;
int vocabSize = 32000;
```

Transformer 为每个 Token 返回一个 512 维向量，但词表有 32000 个 Token，需要输出 32000 个分数。

于是需要这样一段类型转换：

```text
HiddenState        Vector(512)
    ↓  LM Head      LinearLayer(512, 32000)
TokenLogits        Vector(32000)
    ↓  Softmax
ProbabilityDistribution   Vector(32000)
```

LM Head（Language Model Head）本质上就是一个线性层。

### 18.2 Logits 是什么？

先定义一个新类型：

```java title="cs336/TokenLogits.java"
public record TokenLogits(Vector scores) {

    public double scoreOf(TokenId token) {
        return scores.values()[token.value()];
    }
}
```

Logits 是模型对每个 Token 给出的、未经归一化的分数。它不是概率。

```java
TokenLogits logits = new TokenLogits(
        new Vector(new double[]{2.0, 1.0, 0.0, -1.0}));
```

Logits 可以为负数，可以大于 1，也不要求总和等于 1。

定义 LM Head：

```java title="cs336/LanguageModelHead.java"
public interface LanguageModelHead {

    TokenLogits forward(HiddenState input);
}
```

实现：

```java title="cs336/LinearLMHead.java"
public final class LinearLMHead implements LanguageModelHead {

    private final LinearLayer projection;

    public LinearLMHead(int hiddenDim, int vocabSize) {
        this.projection = new LinearLayer(hiddenDim, vocabSize);
    }

    @Override
    public TokenLogits forward(HiddenState input) {

        return new TokenLogits(projection.forward(input.vector()));
    }
}
```

现代 LLM 的输出投影通常不使用 Bias，后面算参数也按无偏置处理。

### 18.3 手动计算一次 LM Head

假设词表只有四个 Token，隐藏维度只有 2：

```java
Vector hidden = new Vector(new double[]{2.0, 1.0});
```

LM Head 的权重矩阵：

```java
double[][] weights = {
    { 1.0, 0.0 }, // 苹果
    { 0.0, 1.0 }, // 香蕉
    { 0.0, 0.0 }, // 鱼
    {-1.0, 1.0 }  // 草
};
```

每一行权重对应一个 Token。依次做点积：

```java
double apple  = dot(hidden, weights[0]); //  2
double banana = dot(hidden, weights[1]); //  1
double fish   = dot(hidden, weights[2]); //  0
double grass  = dot(hidden, weights[3]); // -1
```

再过一次 Softmax：

```data title="四个 Token 的分数与概率" bars="概率" mark="苹果" note="权重固定、HiddenState 变化时，这一整列就会重排——这就是 LM Head 的全部工作。"
Token | Logit | 概率
苹果 | 2.00 | 64.39%
香蕉 | 1.00 | 23.69%
鱼 | 0.00 | 8.71%
草 | -1.00 | 3.21%
```

从这个角度看，Transformer 主体的任务就是不断调整 HiddenState，使它最终能被 LM Head 解读成正确的分布。

权重在训练结束后是固定的，变化的是每个位置送进来的那个向量。

### 18.4 一个有趣的对称结构

回忆第三课的 Embedding：

```java
public interface Embedding {

    Vector encode(TokenId token);
}
```

它的权重矩阵：

```java
Tensor embeddingWeight;

// Shape(vocabSize, hiddenDim) = Shape(32000, 512)
```

LM Head 的权重矩阵：

```java
Tensor lmHeadWeight;

// Shape(vocabSize, hiddenDim) = Shape(32000, 512)
```

两者的 Shape 完全相同，但执行的操作不同。

Embedding 是读一行：

```java
Vector encode(TokenId token) {
    return embeddingWeight.row(token.value());
}
```

LM Head 是和每一行做点积：

```java
TokenLogits decode(HiddenState hidden) {
    return new TokenLogits(lmHeadWeight.matvec(hidden.vector()));
}
```

一个把离散 Token 映射到连续空间，另一个按连续空间里的表示给离散 Token 打分。

那么，为什么要保存两份独立的矩阵？

### 18.5 Weight Tying：权重共享

完全可以让它们使用同一个参数对象：

```java title="cs336/TiedEmbedding.java"
public final class TiedEmbedding {

    private final Parameter weight;

    public TiedEmbedding(int vocabSize, int hiddenDim) {
        this.weight = Parameter.random(Shape.of(vocabSize, hiddenDim));
    }

    public Vector encode(TokenId token) {
        return weight.value().row(token.value());
    }

    public TokenLogits decode(HiddenState hidden) {
        return new TokenLogits(weight.value().matvec(hidden.vector()));
    }
}
```

这里引入一个此前没正式实现的类型：

```java title="cs336/Parameter.java"
public interface Parameter {

    Tensor value();

    Tensor gradient();
}
```

`Parameter` 代表一个可训练的张量。

注意，Weight Tying 不是让两个矩阵拥有相同的初始值，而是让两个组件始终引用同一个参数对象：

```java
embedding.weight() == lmHead.weight();

// true：对象身份相同
```

这样输入表示和输出评分就共享同一个表示空间。

但 `decode(encode(token))` 不一定能还原原始 Token——这不是严格意义上的可逆编码，只是同一个空间里的两个方向。

### 18.6 能节省多少参数？

```stats title="Weight Tying 的参数预算" meta="vocab = 32,000，hidden = 512" note="省的是参数和训练状态，不是计算量。"
## 独立权重
Embedding | 16,384,000 | 32,000 × 512
LM Head | 16,384,000 | 同样的 Shape
合计 | 32,768,000 |
## 共享权重
Shared Weight | 16,384,000 | 一份参数，两个方向
节省 | 16.38M | BF16 存储 31.25 MiB
```

省下来的量对小模型尤其明显，因为词表不会随模型主体一起缩小。举个例子：12 层、512 维、中间维度 1408 的小模型，主体约 38.5M 参数。

| 配置 | 总参数 | 相对共享 |
| --- | --- | --- |
| 共享权重 | 54,931,456 | 1.00× |
| 独立权重 | 71,315,456 | 1.30× |

不共享的话，光这两张表就让总参数多出 29.8%。

不过，共享权重并不消除 LM Head 的矩阵乘法计算量。每个 Token 仍然要和 32000 行做点积——省的是存储和优化器状态。

### 18.7 共享参数如何反向传播？

回忆第八课那句：

```java
parent.grad += current.grad * localDerivative;
```

同一个参数被多条计算路径使用时，梯度必须累加。Weight Tying 正是这种情况。

从概念上看：

```java
Tensor totalGradient = embeddingGradient.add(lmHeadGradient);
```

然后只更新一次：

```java
optimizer.update(sharedWeight, totalGradient);
```

所以 Optimizer 必须按参数对象去重，不能因为两个组件都引用它就把同一个参数更新两遍——这又是第八课 `Set<Scalar>` 靠身份语义活下来的同一个道理。

并非所有 LLM 都用 Weight Tying。独立权重提供更多参数和表示自由度，共享权重提供更好的参数效率。这是架构上的权衡，不是对错。

### 18.8 Training 与 Inference 的输出区别

假设输入：

```java
Tensor tokens;

// Shape(batchSize, sequenceLength) = Shape(8, 1024)
```

Transformer 主体返回：

```java
HiddenStates hidden;

// Shape(8, 1024, 512)
```

训练时要预测每个位置的下一个 Token：

```java
public record SequenceLogits(Tensor scores) {
}

SequenceLogits logits = lmHead.forward(hidden);

// Shape(8, 1024, 32000)
```

一次前向，1024 个位置的预测结果全都在这里。

自回归推理时通常只需要最后一个有效位置：

```java
HiddenState last = hidden.lastValidPosition();

TokenLogits logits = lmHead.forward(last);

ProbabilityDistribution distribution = softmax(logits);

TokenId next = distribution.sample();
```

两种模式用同一套参数，只是需要的输出位置不同。这里还没有 KV Cache，假设每次推理都重算整个上下文。

### 18.9 组装完整的语言模型

至此我们终于可以实现第一课那个接口：

```java title="cs336/DecoderOnlyTransformer.java"
public final class DecoderOnlyTransformer implements LanguageModel {

    private final TiedEmbedding embedding;
    private final List<TransformerBlock> blocks;
    private final RMSNorm finalNorm;

    @Override
    public ProbabilityDistribution predict(TokenSequence context) {

        HiddenStates hidden = embedding.encodeSequence(context);

        for (TransformerBlock block : blocks) {
            hidden = block.forward(hidden);
        }

        hidden = finalNorm.forward(hidden);

        HiddenState last = hidden.last();

        TokenLogits logits = embedding.decode(last);

        return softmax(logits);
    }
}
```

这是一个采用 RMSNorm、RoPE、MHA、SwiGLU、Pre-Norm 和 Weight Tying 的现代 Dense Transformer 的前向结构。

代码仍是教学用 Java 接口，省略了批量适配、构造器和完整的张量自动微分，还不能直接编译训练。

## 至此，我们完成了什么？

```mermaid title="从 Token 到概率分布" note="每一格都是本系列前面的某一课；中间那个 ×N 就是「深度」。"
flowchart TD
  A["Token IDs · 整数序列"] --> B["Embedding · 离散 ID → 连续表示"]
  B --> C["TransformerBlock × N<br/>Attention + RoPE + RMSNorm + SwiGLU + Residual"]
  C --> D["Final RMSNorm"]
  D --> E["LM Head · 连续表示 → TokenLogits"]
  E --> F["Softmax · TokenLogits → ProbabilityDistribution"]
```

我们已经从一个 `HashMap` 统计语言模型，一步步推到了现代 Transformer。

但这个模型即使有十亿参数，随机初始化之后也基本只会输出噪声。

架构定义了模型可以怎么算，训练才决定它最终算什么。

下一课：Teacher Forcing 与 Training Batch。

要理解为什么训练时不必逐个生成 Token、怎么用一次前向同时训练上千个预测任务，以及一盘语料究竟怎样被切成输入张量和目标张量。
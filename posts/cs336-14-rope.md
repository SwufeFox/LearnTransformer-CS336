---
title: 让点积自己知道距离：用强类型 Java 重讲 CS336（十四）
description: 从可学习的位置表讲到正弦编码，再到 RoPE——旋转 Query 和 Key，让点积只看得见相对距离。为什么 RoPE 的接口里没有 Value，以及它并不等于无限上下文。
date: 2026-12-13
category: CS336
tags:
  - Java
  - CS336
  - 位置编码
  - RoPE
---

上一课我们已经基本实现了 Multi-Head Attention。

但还有一个问题：模型怎么知道 Token 出现在哪个位置？

## 第十四课：Positional Encoding 位置编码

### 14.1 Attention 对顺序的感知

考虑两个句子：

```text
狐狸 吃 鸡
鸡 吃 狐狸
```

它们拥有相同的 Token，但含义完全不同。

回顾 Embedding：

```java
public interface Embedding {
    Vector encode(TokenId token);
}
```

无论「狐狸」出现在什么位置，初始 Embedding 都完全相同。

再看 Attention 的检索接口：

```java
Vector retrieve(Query query, AttentionMemory memory);
```

其中：

```java title="cs336/AttentionMemory.java"
public record AttentionMemory(List<Key> keys, List<Value> values) {
}
```

假设我们同时交换两个 Key 及其对应的 Value：

```java
retrieve(query, memoryA);
retrieve(query, permute(memoryA));

// 数学上的返回结果相同
```

因为加权求和不关心顺序。

Causal Mask 确实隐式带来了部分顺序信息——第 i 个位置只能看见前 i 个，所以「看得见多少」和位置有关。但它约束的是可见范围，不是距离：位置 0 和位置 5 对第 6 个位置来说，都只是「可见」，点积里没有任何一项知道它们离得多远。

### 14.2 最简单的方案：Absolute Position Embedding

给每个位置也分配一个向量。

先定义位置类型：

```java title="cs336/Position.java"
public record Position(int index) {
}
```

再定义位置编码接口：

```java title="cs336/PositionEmbedding.java"
public interface PositionEmbedding {

    Vector encode(Position position);
}
```

它与 Token Embedding 几乎完全相同：

```java
Tensor tokenWeights;
// Shape(vocabSize, hiddenDim)

Tensor positionWeights;
// Shape(maxContextLength, hiddenDim)
```

现在每个 Token 的初始隐藏向量由两部分组成：

```java title="cs336/InputEmbedding.java"
Vector encode(TokenId token, Position position) {

    Vector content = tokenEmbedding.encode(token);

    Vector location = positionEmbedding.encode(position);

    return content.add(location);
}
```

类型上是 `TokenId × Position → Vector`：内容与位置是两个独立的输入，合成之后才是 HiddenState。

即使两个 Token 相同，只要位置不同，模型收到的向量就不同。

GPT-2 使用的就是可学习的绝对位置 Embedding。

但这种方案有一个明显的问题：

```java
PositionEmbedding embedding =
        new LearnedPositionEmbedding(4096, 512);

embedding.encode(new Position(4096));

// IndexOutOfBoundsException
```

超过训练时的位置表范围，就没有对应的向量。位置 4096 是查不到的——它从来没有被分配过权重。

能不能不用查找表，直接通过函数算出来？

### 14.3 Sinusoidal Position Encoding

用三角函数生成位置向量：

```java title="cs336/SinusoidalEmbedding.java"
public final class SinusoidalEmbedding implements PositionEmbedding {

    private final int dimension;

    public SinusoidalEmbedding(int dimension) {

        if (dimension <= 0 || dimension % 2 != 0) {
            throw new IllegalArgumentException("维度必须是正偶数：" + dimension);
        }

        this.dimension = dimension;
    }

    @Override
    public Vector encode(Position position) {

        double[] output = new double[dimension];

        for (int i = 0; i < dimension / 2; i++) {

            double frequency = Math.pow(10000.0, -2.0 * i / dimension);

            double angle = position.index() * frequency;

            output[2 * i] = Math.sin(angle);
            output[2 * i + 1] = Math.cos(angle);
        }

        return new Vector(output);
    }
}
```

不同维度用不同频率。以 `dimension = 128` 为例：

| 维度对 i | 频率 | 波长（位置数） |
| --- | --- | --- |
| 0 | 1.0000 | 6.3 |
| 16 | 0.3162 | 19.9 |
| 32 | 0.1000 | 62.8 |
| 64 | 0.0100 | 628.3 |
| 96 | 0.0010 | 6283.2 |
| 126 | 0.0001 | 54410.1 |

高频维度对短距离位置变化更敏感，低频维度在更长的位置尺度上缓慢变化——这张表就是「多尺度」三个字的具体含义。

这种设计不需要任何可训练参数，也是原始 Transformer 论文使用的位置编码方式之一。

不过现代 LLM 更常用另一种设计：不把位置向量加到 HiddenState 上，而是直接修改 Attention 的匹配过程。

### 14.4 RoPE：Rotary Position Embedding

回顾 QKV：

```java
Query query = projectQuery(hiddenState);
Key key = projectKey(hiddenState);
Value value = projectValue(hiddenState);
```

Attention 用 Query 与 Key 的点积做匹配。

所以可以直接在 Query 和 Key 里引入位置信息：

```java title="cs336/RotaryPositionEncoding.java"
public interface RotaryPositionEncoding {

    Query rotate(Query query, Position position);

    Key rotate(Key key, Position position);
}
```

注意这个接口里没有 `Value`。

因为 RoPE 改的是「怎么匹配」，不是「匹配到的东西」。Value 是被读取的内容，它不该随位置变形——否则同一个词在不同位置提供的语义就不一样了。

### 14.5 如何旋转一个向量？

先只考虑二维：

```java title="cs336/Vector2D.java"
public record Vector2D(double x, double y) {
}
```

```java title="cs336/Rotate2D.java"
static Vector2D rotate(Vector2D input, double angle) {

    double cos = Math.cos(angle);
    double sin = Math.sin(angle);

    return new Vector2D(
            input.x() * cos - input.y() * sin,
            input.x() * sin + input.y() * cos);
}
```

它接受一个二维向量和旋转角度，返回旋转后的结果：

```stats title="45° 旋转" meta="rotate([1, 0], π/4)" note="cos 45° = sin 45° = 0.7071，长度仍然是 1。"
## 输入
x, y | 1.0000, 0.0000 | 长度 1
## 输出
新 x | 0.7071 | cos θ
新 y | 0.7071 | sin θ
```

旋转有一个重要性质：不改变向量的长度。

```java
norm(rotate(vector, angle)) == norm(vector);

// 数学上成立
```

它只改变方向。而点积恰好对相对方向敏感——这正是 RoPE 选择旋转而不是相加的理由：加法会把长度和方向一起搅乱，旋转只动方向。

### 14.6 RoPE 最精妙的性质

假设 Query 位于位置 5，Key 位于位置 2，并假设每前进一个位置旋转 0.5 弧度：

```java
Vector2D q = rotate(query, 5.0 * 0.5);
Vector2D k = rotate(key,   2.0 * 0.5);

double score = dot(q, k);
```

现在把两个 Token 同时向后移动 100 个位置：

```java
Vector2D q = rotate(query, 105.0 * 0.5);
Vector2D k = rotate(key,   102.0 * 0.5);

double score = dot(q, k);
```

点积结果在数学上完全相同。

```stats title="相对位置没变，分数就没变" meta="Q、K 均为 [1, 0]" note="共同平移 0 或 +100，点积都是 cos(1.5) = 0.0707。"
## 位置
Q 位置 − K 位置 | 3 | 平移前后都是 3
## 旋转后的点积
共同平移 +0 | 0.0707 | 夹角 1.5 弧度
共同平移 +100 | 0.0707 | 夹角还是 1.5 弧度
```

为什么？因为两个向量同时转过相同的角度，它们之间的夹角不变。

用 Java 风格写这个恒等式：

```java
dot(
    rotate(q, queryAngle),
    rotate(k, keyAngle));
```

等价于：

```java
dot(
    q,
    rotate(k, keyAngle - queryAngle));
```

也就是说，经过 RoPE 处理后，位置对匹配分数的影响只取决于相对位置，而不是两个绝对位置本身。

（真实 RoPE 里每一维的频率不同，旋转量不是「位置 × 常数」，而是「位置 × 该维频率」。上面用单频率是为了让等式看得清。）

### 14.7 从二维扩展到高维

真实模型的 HeadDim 通常远大于 2：

```java
Vector query; // Vector(128)
```

拆成 64 个二维子空间，各自旋转：

```sketch title="相邻两维配对，各自一个频率" note="128 维就配成 64 对；下标越大频率越低，转得越慢。"
<svg viewBox="0 0 704 190">
  <rect class="panel" x="0" y="0" width="704" height="190" rx="10"/>
  <text class="caps" x="24" y="26">HEAD DIM · 8 OF 128</text>
  <g class="node plain"><rect x="24" y="48" width="60" height="36" rx="3"/><text class="mid" x="54" y="71">x₀</text></g>
  <g class="node plain"><rect x="84" y="48" width="60" height="36" rx="3"/><text class="mid" x="114" y="71">x₁</text></g>
  <g class="node plain"><rect x="144" y="48" width="60" height="36" rx="3"/><text class="mid" x="174" y="71">x₂</text></g>
  <g class="node plain"><rect x="204" y="48" width="60" height="36" rx="3"/><text class="mid" x="234" y="71">x₃</text></g>
  <g class="node plain"><rect x="264" y="48" width="60" height="36" rx="3"/><text class="mid" x="294" y="71">x₄</text></g>
  <g class="node plain"><rect x="324" y="48" width="60" height="36" rx="3"/><text class="mid" x="354" y="71">x₅</text></g>
  <g class="node plain"><rect x="384" y="48" width="60" height="36" rx="3"/><text class="mid" x="414" y="71">x₆</text></g>
  <g class="node plain"><rect x="444" y="48" width="60" height="36" rx="3"/><text class="mid" x="474" y="71">x₇</text></g>
  <path class="edge dash" d="M26 100 H142" />
  <text class="small" x="72" y="118">f₀</text>
  <path class="edge dash" d="M146 100 H262" />
  <text class="small" x="192" y="118">f₁</text>
  <path class="edge dash" d="M266 100 H382" />
  <text class="small" x="312" y="118">f₂</text>
  <path class="edge dash" d="M386 100 H502" />
  <text class="small" x="432" y="118">f₃</text>
  <text class="small" x="24" y="160">每一对 (x₂ᵢ, x₂ᵢ₊₁) 当成平面上的一个点，转一个只和 i 有关的角度。</text>
</svg>
```

完整的核心实现：

```java title="cs336/RoPE.java"
public final class RoPE {

    private final int headDim;
    private final double base;

    public RoPE(int headDim, double base) {

        if (headDim <= 0 || headDim % 2 != 0) {
            throw new IllegalArgumentException("headDim 必须是正偶数：" + headDim);
        }

        if (!Double.isFinite(base) || base <= 0) {
            throw new IllegalArgumentException("base 必须是正的有限数：" + base);
        }

        this.headDim = headDim;
        this.base = base;
    }

    Vector rotate(Vector input, Position position) {

        if (input.dimension() != headDim) {
            throw new IllegalArgumentException(
                    "维度不一致：" + input.dimension() + " vs " + headDim);
        }

        double[] output = new double[headDim];

        for (int i = 0; i < headDim; i += 2) {

            double frequency = Math.pow(base, -(double) i / headDim);

            double angle = position.index() * frequency;

            double cos = Math.cos(angle);
            double sin = Math.sin(angle);

            double x = input.values()[i];
            double y = input.values()[i + 1];

            output[i] = x * cos - y * sin;
            output[i + 1] = x * sin + y * cos;
        }

        return new Vector(output);
    }
}
```

传统 RoPE 通常使用：

```java
RoPE rope = new RoPE(128, 10000.0);
```

其中 `base` 控制不同维度的频率分布。

这里采用相邻维度配对的教学实现。部分实际模型采用前后半区配对，加载预训练权重时必须保持对应模型的约定——配对方式错了不会报错，只会让模型悄悄变傻。

### 14.8 将 RoPE 加入 Transformer

之前的 Attention：

```java
Tensor q = Wq.forward(input);
Tensor k = Wk.forward(input);
Tensor v = Wv.forward(input);

Tensor scores = q.matmul(k.transpose(-2, -1));
```

现在只需在拆分 Head 之后、计算点积之前加两步：

```java
Tensor q = splitHeads(Wq.forward(input));
Tensor k = splitHeads(Wk.forward(input));
Tensor v = splitHeads(Wv.forward(input));

q = rope.apply(q, positions);
k = rope.apply(k, positions);

Tensor scores = q.matmul(k.transpose(-2, -1));

scores = scores.divide(Math.sqrt(headDim));

Tensor weights = scores
        .add(causalMask)
        .softmax(-1);

Tensor output = weights.matmul(v);
```

14.4 那个接口是类型层面的表述；落到 Tensor 上就是这两行——旋转只作用在最后两个维度，Batch 和 Head 轴原样穿过。

RoPE 不增加可训练参数，不改变 Tensor 的 Shape，也不需要显式构建相对位置矩阵。

但能算任意位置的旋转角度，不等于模型天然拥有无限的上下文泛化能力。超出训练长度之后，仍可能出现明显的性能下降——旋转角度依然有效，只是模型没在那个角度范围内学过东西。

## 当前进度

| 组件 | 已掌握 |
| --- | --- |
| Token Embedding | ✓ |
| Linear Layer | ✓ |
| Activation | ✓ |
| Loss Function | ✓ |
| Autograd | ✓ |
| Tensor Operations | ✓ |
| Multi-Head Attention | ✓ |
| RoPE | ✓ |
| Normalization | 待学习 |
| Residual Connection | 待学习 |
| SwiGLU | 待学习 |

下一课：Normalization（归一化）与 RMSNorm。

研究为什么神经网络堆叠几十层之后，浮点数的尺度会逐渐失控，以及怎么在不破坏主要信息结构的前提下稳定深层网络的训练。
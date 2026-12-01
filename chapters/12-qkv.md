---
title: '把「值得读」和「读什么」拆开'
subtitle: 'Query、Key、Value 与 √d 缩放'
description: '上一章同一个向量既当 Key 又当 Value，这一章把三种职责拆成三个类型，各自配一个 LinearLayer。再补上除以 √d 的理由——以及不做这件事时 Softmax 会怎样饱和。'
updated: '2026-12-11'
---

上一章我们实现了最原始的 Attention：

```java
double score = dot(reader, source);
```

然后根据 Score 对 Source 向量加权求和。

问题在于：信息的检索方式与信息的内容耦合在了一起。

## 12.1 从数据库理解 Attention

假设存在一个数据库接口：

```java
public interface Database<K, V> {

    V get(K key);
}
```

查询过程是：

```java
Value result = database.get(key);
```

但传统数据库通常需要精确匹配 Key。

Attention 更像一个支持模糊匹配的数据库：

```java title="cs336/SoftDatabase.java"
public interface SoftDatabase<Q, K, V> {

    double match(Q query, K key);

    V retrieve(Q query);
}
```

它不返回唯一匹配的记录，而是按匹配程度把多个 Value 加权组合之后返回。

这叫 Soft Retrieval（软检索）。

## 12.2 职责分离

先严格定义三种数据类型：

```java title="cs336/QKV.java"
public record Query(Vector vector) {
}

public record Key(Vector vector) {
}

public record Value(Vector vector) {
}
```

底层全部是 `Vector`，但三个类型的语义完全不同：

| 类型 | 职责 |
| --- | --- |
| Query | 当前 Token 想寻找什么信息 |
| Key | 当前 Token 可以被怎样的信息需求匹配 |
| Value | 当前 Token 实际提供什么信息 |

于是评分函数可以重新定义：

```java
double score(Query query, Key key) {
    return Geometry.dot(query.vector(), key.vector());
}
```

注意 `score()` 根本不需要访问 `Value`。

信息的匹配和信息的提取，从签名上就已经分离了。

## 12.3 Q、K、V 从哪里来？

每个 Token 最初只有一个隐藏向量：

```java title="cs336/HiddenState.java"
public record HiddenState(Vector vector) {
}
```

而我们需要从中提取三种不同的表示。还记得第四章的 `LinearLayer` 吗？

```java title="cs336/AttentionProjection.java"
public final class AttentionProjection {

    private final LinearLayer queryProjection;
    private final LinearLayer keyProjection;
    private final LinearLayer valueProjection;

    public Query query(HiddenState input) {
        return new Query(queryProjection.forward(input.vector()));
    }

    public Key key(HiddenState input) {
        return new Key(keyProjection.forward(input.vector()));
    }

    public Value value(HiddenState input) {
        return new Value(valueProjection.forward(input.vector()));
    }
}
```

三个 `LinearLayer` 各自拥有独立的可训练权重，通常记作 `Wq`、`Wk`、`Wv`。

```sketch title="一份输入，三种表示" note="三个投影是三个独立参数矩阵；怎么分、分多少，都由训练决定。"
<svg viewBox="0 0 704 200">
  <rect class="panel" x="0" y="0" width="704" height="200" rx="10"/>
  <text class="caps" x="24" y="26">PROJECTION · 512 → 64 × 3</text>
  <g class="node plain"><rect x="24" y="76" width="150" height="44" rx="4"/><text class="mid" x="99" y="103">HiddenState · 512</text></g>
  <path class="edge" d="M178 98 L292 56" marker-end="url(#arrow)"/>
  <path class="edge" d="M178 98 L292 96" marker-end="url(#arrow)"/>
  <path class="edge" d="M178 98 L292 136" marker-end="url(#arrow)"/>
  <text class="small" x="230" y="74">Wq</text>
  <text class="small" x="232" y="92">Wk</text>
  <text class="small" x="230" y="112">Wv</text>
  <g class="node blue"><rect x="296" y="36" width="150" height="40" rx="4"/><text class="mid" x="371" y="61">Query · 64</text></g>
  <g class="node teal"><rect x="296" y="76" width="150" height="40" rx="4"/><text class="mid" x="371" y="101">Key · 64</text></g>
  <g class="node orange"><rect x="296" y="116" width="150" height="40" rx="4"/><text class="mid" x="371" y="141">Value · 64</text></g>
  <text class="small" x="24" y="186">同一个输入向量，经过三个不同的矩阵，得到三种用途不同的表示。</text>
</svg>
```

以一个隐藏维度 512、单头维度 64 的 Attention Head 为例，一共需要多少参数？

```stats title="一个 Head 的三个投影" meta="512 → 64，各带 bias" note="参数量公式沿用第四章：inputDim × outputDim + outputDim。"
## 每组投影
Wq（512→64） | 32,832 | 32,768 个权重 + 64 个 bias
Wk / Wv 同上 | 32,832 × 2 | 结构完全一样
## 合计
这一个 Head | 98,496 | 三组相加
```

这些矩阵不是程序员指定的规则，而是模型通过反向传播学出来的。

## 12.4 手动执行一次 QKV Attention

输入序列仍然是：

```text
猫 喜欢 吃
```

经过 Projection，得到以下人为构造的向量：

| Token | Query | Key | Value |
| --- | --- | --- | --- |
| 猫 | [0, 1] | [2, 0] | [3, 1] |
| 喜欢 | [1, 1] | [0, 1] | [0, 2] |
| 吃 | [1, 0] | [0, 1] | [1, 0] |

现在让「吃」读取整个上下文。先取它的 Query：

```java
Query query = queries.get(2);

// Vector(1, 0)
```

分别与三个 Key 做点积：

```java
double catScore  = dot(query, catKey);
// 2.0

double likeScore = dot(query, likeKey);
// 0.0

double eatScore  = dot(query, eatKey);
// 0.0
```

暂时不缩放，直接 Softmax，然后按权重读取 **Value**——不是 Key：

```stats title="「吃」读到的东西" meta="scores = [2.0, 0.0, 0.0]" note="权重来自 Key，读取内容来自 Value，两者在这里第一次分开。"
## 分数与权重
猫 | 2.0 → 78.70% | dot([1,0], [2,0])
喜欢 | 0.0 → 10.65% | 正交，但没被压到零
吃 | 0.0 → 10.65% | 同上
## 聚合结果
output | [2.4675, 1.0000] | 0.7870×[3,1] + 0.1065×[0,2] + 0.1065×[1,0]
```

最终得到的是一个融合了上下文信息的向量。

这里最重要的架构性质：猫的 Key 可以改变，而它的 Value 不必改变。

模型可以独立地学习「如何寻找信息」与「找到之后如何使用」。

## 12.5 为什么需要 Scaled Dot Product？

实际的 Attention 并不直接使用点积结果：

```java title="cs336/ScaledScore.java"
static double score(Query query, Key key) {

    int dimension = query.vector().dimension();

    return Geometry.dot(query.vector(), key.vector())
            / Math.sqrt(dimension);
}
```

为什么要除以维度的平方根？

假设 Query 和 Key 的每个元素都是独立的随机变量，均值 0、方差 1，那么：

```java
double score = 0.0;

for (int i = 0; i < dimension; i++) {
    score += query[i] * key[i];
}
```

每一项乘积的方差是 1，d 项相加后方差是 d——所以点积的标准差是 √d，随维度增长：

| 向量维度 | 点积标准差（上述假设下） |
| --- | --- |
| 4 | 2 |
| 16 | 4 |
| 64 | 8 |
| 256 | 16 |
| 1024 | 32 |

而 Softmax 对数值尺度非常敏感。

取四个分数 0、1、2、3，把它们整体乘以 8，再各看一次归一化结果：

```data title="把分数拉伸 8 倍之后" bars="权重（×8）" mark="3" note="分数之间的差值放大了 8 倍，2.4 的差距就足以让 softmax 几乎只选中一个位置。"
Score | 权重（×1） | 权重（×8）
0 | 3.21% | 0.00%
1 | 8.71% | 0.00%
2 | 23.69% | 0.03%
3 | 64.39% | 99.97%
```

分数差距过大时，Softmax 越来越接近只选一个元素，梯度也趋近于零——分布退化成 one-hot，就没法再往任何方向调整了。

所以实际计算用：

```java
double scaledScore = rawScore / Math.sqrt(keyDimension);
```

在上面那组随机变量假设下，这能把点积的标准差重新压回 1 附近。

这就是 Scaled Dot-Product Attention 里 Scaled 的含义。

## 12.6 封装 Attention Head

现在可以给出一个完整的单头 Attention 接口：

```java title="cs336/AttentionMemory.java"
public record AttentionMemory(List<Key> keys, List<Value> values) {

    public AttentionMemory {
        keys = List.copyOf(keys);
        values = List.copyOf(values);

        if (keys.size() != values.size()) {
            throw new IllegalArgumentException(
                    "Key 与 Value 数量不一致：" + keys.size() + " vs " + values.size());
        }
    }
}
```

```java title="cs336/AttentionHead.java"
public interface AttentionHead {

    Vector retrieve(Query query, AttentionMemory memory);
}
```

核心实现：

```java title="cs336/SingleHeadAttention.java"
public Vector retrieve(Query query, AttentionMemory memory) {

    int count = memory.keys().size();
    int keyDim = memory.keys().getFirst().vector().dimension();

    double[] scores = new double[count];

    for (int i = 0; i < count; i++) {

        scores[i] = Geometry.dot(
                query.vector(),
                memory.keys().get(i).vector()) / Math.sqrt(keyDim);
    }

    AttentionWeights weights = softmax(new AttentionScores(scores));

    return aggregate(
            memory.values().stream().map(Value::vector).toList(),
            weights);
}
```

这里 `keyDim` 从 Key 自己身上取，而不是借 Query 的维度——两者现在恰好都是 64，但这个等式是投影配置给的，不是类型保证的。真要让编译器管，`Query` 和 `Key` 就得带上维度参数。

这是一份单 Query 的教学实现：假设 Memory 里只有当前位置及之前的 Token，也没有引入批量矩阵运算。

## 12.7 一个新的架构问题

假设一个 Token 同时需要寻找：

```java
Query subjectQuery;  // 主语是谁？

Query temporalQuery; // 前面提到的时间是什么？

Query syntaxQuery;   // 当前句子的语法结构是什么？
```

单个 Attention Head 只有一套 Q、K、V 投影，以及一组聚合权重。

能不能让模型同时学习多种不同的信息检索方式？

```java
List<AttentionHead> heads;
```

这就是 Multi-Head Attention（多头注意力）的起点。

下一章从单头 Attention 推导多头 Attention，并用第十章的 Shape System 严格追踪 QKV 在 Transformer 内部的全部维度变化。

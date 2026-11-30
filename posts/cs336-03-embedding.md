---
title: Token 之间终于有了距离：用强类型 Java 重讲 CS336（三）
description: 把 TokenId 映射成二维平面上的点，定义距离和点积，然后发现 Embedding 根本不是算法，是一张可训练的查找表——狐狸的坐标没人规定，是训出来的。
date: 2026-12-02
category: CS336
tags:
  - Java
  - CS336
  - Embedding
  - 向量
---

上一课撞在 `HashMap` 的墙上：不同的键之间不存在任何相似度，因此学到的知识没法迁移。

这一课给每个 Token 一个坐标。

## 第三课：Embedding 与连续表示

### 3.1 从离散类型到连续类型

首先定义向量：

```java title="cs336/Vector.java"
public record Vector(double[] values) {

    public Vector {
        values = values.clone(); // record 里放数组，别名要自己防住
    }

    public int dimension() {
        return values.length;
    }
}
```

向量就是一个有序的数值序列。

严格一点，访问器里也该 clone，但那样每次点积都要多拷一份数组——这是本系列里「类型更严」和「跑得更快」第一次正面冲突，后面做 kernel 的时候还会撞上。

接下来定义 `Embedding` 接口。上一课先写成了 `float[] encode(TokenId)`，这里换成 `Vector`，距离和点积才有地方挂维度检查：

```java title="cs336/Embedding.java"
public interface Embedding {

    Vector encode(TokenId token);

    int dimension();
}
```

假设我们有一个二维 Embedding：

| Token | 向量 |
| --- | --- |
| 猫 | `Vector(0.9, 0.8)` |
| 狗 | `Vector(0.8, 0.7)` |
| 狐狸 | `Vector(0.8, 0.9)` |
| 汽车 | `Vector(0.1, 0.2)` |
| 卡车 | `Vector(0.2, 0.1)` |

```sketch title="五个 Token 在二维空间里的位置" note="人为构造的示例，不是真实模型学出来的结果。"
<svg viewBox="0 0 704 260">
  <rect class="panel" x="0" y="0" width="704" height="260" rx="10"/>
  <text class="caps" x="24" y="30">EMBEDDING SPACE · 2D</text>
  <path class="edge" d="M60 220 H340" marker-end="url(#arrow)"/>
  <path class="edge" d="M60 220 V26" marker-end="url(#arrow)"/>
  <text class="small" x="360" y="240">dim 0</text>
  <text class="small" x="36" y="34">dim 1</text>
  <text class="small" x="52" y="238">0</text>
  <text class="small" x="42" y="120">0.5</text>
  <text class="small" x="327" y="238">1.0</text>
  <circle cx="294" cy="68" r="4" fill="#b4552d"/>
  <text class="small" x="302" y="64">猫 (0.9, 0.8)</text>
  <circle cx="268" cy="87" r="4" fill="#b4552d"/>
  <text class="small" x="276" y="106">狗 (0.8, 0.7)</text>
  <circle cx="268" cy="49" r="4" fill="#b4552d"/>
  <text class="small" x="276" y="42">狐狸 (0.8, 0.9)</text>
  <circle cx="86" cy="182" r="4" fill="#3f6f63"/>
  <text class="small" x="94" y="176">汽车 (0.1, 0.2)</text>
  <circle cx="112" cy="201" r="4" fill="#3f6f63"/>
  <text class="small" x="122" y="205">卡车 (0.2, 0.1)</text>
  <text class="small" x="420" y="90">动物挤在右上角，</text>
  <text class="small" x="420" y="108">交通工具挤在左下角。</text>
  <text class="small" x="420" y="132">坐标之间出现了一个</text>
  <text class="small" x="420" y="150">以前不存在的量：距离。</text>
</svg>
```

原来毫无联系的 Token ID，现在拥有了几何关系。

但是，我们还需要定义如何衡量这种关系。

### 3.2 欧几里得距离

首先想到的方法是计算两个向量之间的距离。

```java title="cs336/Geometry.java"
static double distance(Vector a, Vector b) {
    if (a.dimension() != b.dimension()) {
        throw new IllegalArgumentException("Dimension mismatch");
    }

    double sum = 0.0;

    for (int i = 0; i < a.dimension(); i++) {
        double diff = a.values()[i] - b.values()[i];

        sum += diff * diff;
    }

    return Math.sqrt(sum);
}
```

例如：

```java
distance(cat, dog);  // 0.1414
distance(cat, car);  // 1.0000
```

猫和狗更接近，猫和汽车距离更远。这跟人的直觉一致——但直觉一致不等于这个量有用。

Transformer 里真正被大量使用的运算不是距离，而是点积（Dot Product）。

### 3.3 点积

定义如下：

```java title="cs336/Geometry.java"
static double dot(Vector a, Vector b) {
    if (a.dimension() != b.dimension()) {
        throw new IllegalArgumentException("Dimension mismatch");
    }

    double result = 0.0;

    for (int i = 0; i < a.dimension(); i++) {
        result += a.values()[i] * b.values()[i];
    }

    return result;
}
```

点积接收两个向量，返回一个标量。

```java
Vector a = new Vector(new double[]{1, 2, 3});
Vector b = new Vector(new double[]{4, 5, 6});

double result = dot(a, b);

// 1*4 + 2*5 + 3*6
// = 32.0
```

注意两件事：返回类型从 `Vector` 塌缩成了 `double`；以及它不检查长度是否相等之外的东西——点积对长度是敏感的，`dot(2a, b) == 2 * dot(a, b)`。

所以点积衡量的是「方向匹配程度」与「长度」的乘积。要看纯粹的方向，得先把长度归一化。

### 3.4 点积的几何意义

两个单位向量之间的点积，就等于夹角余弦。

```stats title="两个单位向量：θ = 40°" meta="cos 40° = 0.766" note="单位向量时，点积退化成纯粹的夹角信息。"
## 几何量
夹角 | 40° | a 与 b 之间
点积 | 0.766 | 正好是 cos 40°
方向关系 | 正相关 | 夹角小于 90°
```

夹角 0° 时点积为 1（完全同向），90° 时为 0（正交，互不相干），180° 时为 −1（完全反向）。中间是连续的：

| 夹角 | 点积 |
| --- | --- |
| 0° | 1 |
| 60° | 0.5 |
| 90° | 0 |
| 120° | −0.5 |
| 180° | −1 |

这意味着我们可以用一个简单的乘加运算来衡量方向上的匹配程度，而且它给出的不是真/假，是一个带符号、可比较的连续值。

记住这个运算。后面的 Attention、线性层、矩阵乘法都会大量使用它——Attention 里的 $QK^\top$ 就是一堆点积排成矩阵。

### 3.5 Embedding 的底层实现

实际上，Embedding 并不是什么复杂算法。

它就是一张可训练的查找表。

```java title="cs336/EmbeddingTable.java"
public final class EmbeddingTable implements Embedding {

    private final double[][] weights;

    public EmbeddingTable(int vocabSize, int dimension) {
        this.weights = new double[vocabSize][dimension];
    }

    @Override
    public Vector encode(TokenId token) {
        return new Vector(weights[token.value()]); // Vector 的构造器会 clone
    }

    @Override
    public int dimension() {
        return weights[0].length;
    }
}
```

假设词表大小为 5、向量维度为 3，那么 `encode(TokenId(2))` 就是读出第三行：

```sketch title="encode(TokenId(2)) 只做一件事：取一行" note="5 × 3 的表，索引 2 对应狐狸。整张表就是参数。"
<svg viewBox="0 0 704 200">
  <rect class="panel" x="0" y="0" width="704" height="200" rx="10"/>
  <text class="caps" x="24" y="30">WEIGHTS · 5 × 3</text>
  <g class="node plain"><rect x="24" y="44" width="216" height="24" rx="3"/><text class="small" x="34" y="60">TokenId(0)   −0.31  0.44  0.07</text></g>
  <g class="node plain"><rect x="24" y="70" width="216" height="24" rx="3"/><text class="small" x="34" y="86">TokenId(1)    0.12  −0.05  0.33</text></g>
  <g class="node orange"><rect x="24" y="96" width="216" height="24" rx="3"/><text class="small" x="34" y="112">TokenId(2)    0.80   0.90  −0.41</text></g>
  <g class="node plain"><rect x="24" y="122" width="216" height="24" rx="3"/><text class="small" x="34" y="138">TokenId(3)    0.03   0.21  0.18</text></g>
  <g class="node plain"><rect x="24" y="148" width="216" height="24" rx="3"/><text class="small" x="34" y="164">TokenId(4)   −0.22   0.09  0.27</text></g>
  <path class="edge" d="M248 108 H296" marker-end="url(#arrow)"/>
  <g class="node teal"><rect x="300" y="86" width="196" height="44" rx="4"/><text class="mid" x="398" y="113">Vector(0.80, 0.90, −0.41)</text></g>
  <text class="small" x="300" y="152">没有乘法，没有激活函数，</text>
  <text class="small" x="300" y="170">只有一次数组索引。</text>
</svg>
```

如果词表大小为 32,000、维度为 512，这张表就有 16,384,000 个可训练参数。

这些参数本质上就是数组里的浮点数。用 `double` 是 131 MB，换成真实实现用的 `float` 是 65 MB——CS336 第二讲里的「资源记账」，第一次在这里出现具体的数字。

### 3.6 谁决定狐狸的向量是什么？

这是最关键的问题。

我们不会人为规定：

```java
fox[0] = cuteness;
fox[1] = intelligence;
fox[2] = aggressiveness;
```

而是随机初始化：

```java title="cs336/EmbeddingTable.java"
Random random = new Random(42);

for (int i = 0; i < vocabSize; i++) {
    for (int j = 0; j < dimension; j++) {
        weights[i][j] = random.nextGaussian() * 0.02;
    }
}
```

此时这些向量基本没有语义，位置是随机的。

训练过程不断调整这些浮点数，使得模型能更准确地预测下一个 Token。语义结构是训练的产物，而不是提前定义好的属性——「cuteness」这个维度从来不存在于任何人的设计里。

还有一句必须说清楚：单独一张 Embedding 查找表不会自动产生泛化能力。它只是把离散 ID 换成了坐标；真正让知识跨 Token 共享的，是后续作用于这些向量的、共享参数的计算网络。

这句话是下一课的入口。

## 小结：现在有三个类型

```java
public record TokenId(int value) { }

public record Vector(double[] values) { }

public interface Embedding {
    Vector encode(TokenId token);
    int dimension();
}
```

我们能将 Token 转换成向量，但还不能将向量转换成预测结果。

中间缺的那一层，是把向量映射成新向量的可训练运算。下一课推导 Linear Layer（线性层）：一组可训练的权重如何把一个向量变成另一个向量，以及为什么矩阵乘法会构成现代神经网络的计算主体。
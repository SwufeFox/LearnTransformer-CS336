---
title: 张量只是一个数组加一组 stride：用强类型 Java 重讲 CS336（九）
description: 把 Scalar 升级成 Tensor：存储与形状分离，二维坐标靠 stride 折成一维下标。为什么 Shape 用 List<Integer> 而不是 int[]，以及把 Shape 写进类型能换来什么。
date: 2026-12-08
category: CS336
tags:
  - Java
  - CS336
  - Tensor
  - 形状
---

上一课我们实现了一个标量自动微分引擎。

但一个模型如果有十亿参数，为每个浮点数建一个 `Scalar` 对象、再维护对象之间的依赖关系，计算和内存开销都会大到无法接受。

所以计算的基本单位要从 `Scalar` 升级为 `Tensor`（张量）。

## 第九课：Tensor 与 Shape System

### 9.1 统一数据类型

之前我们用了几种不同的数据类型：

```java
double scalar;
double[] vector;
double[][] matrix;
double[][][] batch;
```

它们看起来是不同的东西，本质上都是按某种结构排列的浮点数。

可以统一成一个类型：

```java title="cs336/Tensor.java"
public final class Tensor {

    private final Shape shape;
    private final float[] data;
}
```

其中：

- `data` 负责保存实际数值。
- `shape` 负责描述这些数值应当如何组织。

这是存储与逻辑结构分离的设计：内存里只有一串浮点数，「二维」「三维」是我们额外贴上去的解释。

### 9.2 Shape：形状

首先定义 `Shape` 类型：

```java title="cs336/Shape.java"
public record Shape(List<Integer> dimensions) {

    public Shape {
        dimensions = List.copyOf(dimensions);

        for (int dim : dimensions) {
            if (dim <= 0) {
                throw new IllegalArgumentException("每个维度必须为正：" + dimensions);
            }
        }
    }

    public int rank() {
        return dimensions.size();
    }

    public int size(int axis) {
        return dimensions.get(axis);
    }

    public int numel() {
        int result = 1;

        for (int dim : dimensions) {
            result = Math.multiplyExact(result, dim);
        }

        return result;
    }
}
```

两个刻意的选择。

用 `List<Integer>` 而不是 `int[]`：record 的 `equals` 对数组比较的是引用，`Shape(2, 3)` 和另一个 `Shape(2, 3)` 会被判成不等，放进 `HashMap` 就是两个键。用 `List` 才有值语义。

`numel()` 用 `Math.multiplyExact` 而不是裸乘：维度乘爆 `int` 的时候直接抛异常，不会安静地回绕成一个负数，然后让你去查为什么数组长度为负。

这里引入三个概念：

| 概念 | 含义 |
| --- | --- |
| Rank | 张量具有多少个轴 |
| Dimension size | 某个轴的长度 |
| Numel | 张量包含的元素总数 |

于是之前所有数据结构都能统一表达：

```data title="标量、向量、矩阵、张量，只是 Shape 不同" bars="Numel" note="Numel 是元素个数，不是字节数；FP32 要再乘 4。"
结构 | Shape | Rank | Numel
标量 | Shape() | 0 | 1
向量 | Shape(3) | 1 | 3
矩阵 | Shape(2, 3) | 2 | 6
三维张量 | Shape(3, 2, 3) | 3 | 18
批量的隐状态 | Shape(8, 1024, 512) | 3 | 4,194,304
```

注意 Tensor 并不一定是三维的。标量、向量和矩阵都是 Tensor 的特殊情况——`rank = 0` 的 `Shape()` 就是一个标量，它只有一个元素。

### 9.3 为什么底层只需要一维数组？

假设我们有这样一个矩阵：

```java
float[][] matrix = {
    {1, 2, 3},
    {4, 5, 6}
};
```

实际上可以把它存成：

```java
float[] data = {1, 2, 3, 4, 5, 6};

Shape shape = new Shape(List.of(2, 3));
```

没有任何信息损失。

但这时如果要访问 `matrix[1][2]`（值是 6），怎么把二维坐标转换成一维数组的下标？

```java
int offset = row * columnCount + column;

data[offset];
```

具体来说：

```java
int row = 1;
int column = 2;
int columnCount = 3;

int offset = 1 * 3 + 2;

// offset == 5
// data[5] == 6
```

```sketch title="行的连续性来自布局，不来自数组维度" note="二维只是解释方式；真正被分配的是这六个连续的 float。"
<svg viewBox="0 0 704 200">
  <rect class="panel" x="0" y="0" width="704" height="200" rx="10"/>
  <text class="caps" x="24" y="30">ROW-MAJOR · 2 × 3</text>
  <g class="node plain"><rect x="24" y="56" width="56" height="40" rx="3"/><text class="mid" x="52" y="81">1</text></g>
  <g class="node plain"><rect x="80" y="56" width="56" height="40" rx="3"/><text class="mid" x="108" y="81">2</text></g>
  <g class="node plain"><rect x="136" y="56" width="56" height="40" rx="3"/><text class="mid" x="164" y="81">3</text></g>
  <g class="node plain"><rect x="24" y="96" width="56" height="40" rx="3"/><text class="mid" x="52" y="121">4</text></g>
  <g class="node plain"><rect x="80" y="96" width="56" height="40" rx="3"/><text class="mid" x="108" y="121">5</text></g>
  <g class="node orange"><rect x="136" y="96" width="56" height="40" rx="3"/><text class="mid" x="164" y="121">6</text></g>
  <path class="edge" d="M196 96 H302" marker-end="url(#arrow)"/>
  <g class="node plain"><rect x="310" y="76" width="58" height="40" rx="3"/><text class="mid" x="339" y="101">1</text></g>
  <g class="node plain"><rect x="368" y="76" width="58" height="40" rx="3"/><text class="mid" x="397" y="101">2</text></g>
  <g class="node plain"><rect x="426" y="76" width="58" height="40" rx="3"/><text class="mid" x="455" y="101">3</text></g>
  <g class="node plain"><rect x="484" y="76" width="58" height="40" rx="3"/><text class="mid" x="513" y="101">4</text></g>
  <g class="node plain"><rect x="542" y="76" width="58" height="40" rx="3"/><text class="mid" x="571" y="101">5</text></g>
  <g class="node orange"><rect x="600" y="76" width="58" height="40" rx="3"/><text class="mid" x="629" y="101">6</text></g>
  <text class="small" x="24" y="156">内存里没有「行」和「列」</text>
  <text class="small" x="310" y="156">只有这六个连续的 float</text>
  <text class="small" x="24" y="180">matrix[1][2] → 1 × 3 + 2 = 5 → data[5]</text>
</svg>
```

这种排列方式称为 Row-major Order（行优先存储）。

### 9.4 Stride：步幅

刚才的索引规则可以进一步抽象。

对 `Shape(2, 3)` 来说：

- 沿着第 0 个轴前进一步，需要在底层数组里跳过 3 个元素。
- 沿着第 1 个轴前进一步，只需要跳过 1 个元素。

因此：

```java
int[] strides = {3, 1};
```

```stats title="一次索引 = 两次乘加" meta="Shape(2, 3)，row = 1，column = 2" note="不管多少维，都是同一套规则：下标点乘 stride 再求和。"
## 地址计算
offset | 1 × 3 + 2 × 1 = 5 | 一维数组下标
data[5] | 6.0 | 那次乘法读到的值
## 换一个形状
Shape(2, 3, 4) | strides = {12, 4, 1} | 最内侧轴步幅恒为 1
```

这个规则可以推广到任意维度。例如：

```java
Shape shape = new Shape(List.of(2, 3, 4));

int[] strides = {12, 4, 1};
```

访问其中一个元素：

```java
int offset = index0 * 12
           + index1 * 4
           + index2 * 1;
```

于是不论 Tensor 有多少维，我们只需要一个一维数组和一组 Stride。

### 9.5 实现 Tensor

```java title="cs336/Tensor.java"
public final class Tensor {

    private final Shape shape;
    private final float[] data;
    private final int[] strides;

    public Tensor(Shape shape, float[] data) {

        if (shape.numel() != data.length) {
            throw new IllegalArgumentException("Shape mismatch");
        }

        this.shape = shape;
        this.data = data.clone();
        this.strides = new int[shape.rank()];

        int stride = 1;

        for (int i = shape.rank() - 1; i >= 0; i--) {
            strides[i] = stride;
            stride *= shape.size(i);
        }
    }

    public float get(int... indices) {

        if (indices.length != shape.rank()) {
            throw new IllegalArgumentException("Rank mismatch");
        }

        int offset = 0;

        for (int i = 0; i < indices.length; i++) {

            if (indices[i] < 0 || indices[i] >= shape.size(i)) {
                throw new IndexOutOfBoundsException(
                        "axis " + i + " 越界：" + indices[i]);
            }

            offset += indices[i] * strides[i];
        }

        return data[offset];
    }

    public Shape shape() {
        return shape;
    }
}
```

现在可以用同一个类表示任意维度的数值结构：

```java
Tensor matrix = new Tensor(
        new Shape(List.of(2, 3)),
        new float[]{1, 2, 3, 4, 5, 6});

matrix.get(0, 0); // 1.0
matrix.get(1, 2); // 6.0
```

`get(int... indices)` 用变长参数，是为了让 `get(1, 2)` 和 `get(1, 2, 3)` 共用同一个入口；代价是维数错误只能在运行时发现——这正是 9.6 那层包装类型想补上的东西。

这里的实现只支持连续的行优先存储，暂不支持空维度、非连续视图及自动微分，也没有编译测试过。

### 9.6 为什么 Shape 对 LLM 如此重要？

假设我们正在训练一个 Transformer：

```java title="cs336/ModelConfig.java"
public record ModelConfig(
        int vocabSize,
        int hiddenDim,
        int contextLength,
        int batchSize) {
}

ModelConfig config = new ModelConfig(32000, 512, 1024, 8);
```

其中 `batchSize = 8` 表示同时处理八条序列。

Embedding 的输出就不再是简单的 `Vector`，而是一个三维 Tensor：`Shape(8, 1024, 512)`。

```text
8 × 1024 × 512 = 4,194,304 个浮点数
FP32 存储 = 16 MiB
```

四个维度、三个数字，任何一个写错都会让整条链路崩掉，而且这种错误常常不是崩溃，是安静地算出一个形状对得上、语义不对的东西。

所以我们可以进一步引入带语义约束的类型：

```java title="cs336/Semantics.java"
public record HiddenStates(Tensor tensor) {
}

public record Logits(Tensor tensor) {
}

public record AttentionWeights(Tensor tensor) {
}
```

这样即使底层都是 Tensor，也能靠 Java 类型系统区分用途：

```java title="cs336/TransformerBlock.java"
public interface TransformerBlock {

    HiddenStates forward(HiddenStates input);
}

public interface LanguageModelHead {

    Logits forward(HiddenStates input);
}
```

包装类型本身几乎不增加成本——一个 record 就是一次引用，逃逸分析通常能把它抹掉——换来的是签名自解释：看到 `Logits forward(HiddenStates)`，你不会把它和 `AttentionWeights` 搞混。

当然，这些包装类型只能在编译期约束语义类别，实际的维度匹配仍然需要运行时校验。

这就是我们之后理解整个 Transformer 的方式：追踪每个函数的输入类型、输出类型和 Shape 变换。

下一课：Tensor Operations。

我们会依次推导 `reshape()`、`transpose()`、`broadcast()` 和 `matmul()`，尤其是矩阵乘法如何把之前的 `LinearLayer` 从逐个 Token 计算，升级为同时处理整个 Batch。
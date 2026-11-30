---
title: 改形状，不搬数据：用强类型 Java 重讲 CS336（十）
description: reshape 只改 Shape，transpose 只交换 stride，broadcast 干脆让 stride 变 0——一个元素都不用移动。然后才是真正烧算力的 matmul：一层 8192 个 Token 的前向就是 171.8 亿次浮点运算。
date: 2026-12-09
category: CS336
tags:
  - Java
  - CS336
  - Tensor
  - 矩阵乘法
---

上一课我们建立了 `Tensor` 的基础数据结构：

```java
final class Tensor {
    Shape shape;
    float[] data;
    int[] strides;
}
```

接下来学四种最重要的张量运算：

```java title="cs336/TensorOperations.java"
public interface TensorOperations {

    Tensor reshape(Tensor input, Shape target);

    Tensor transpose(Tensor input, int axisA, int axisB);

    Tensor broadcast(Tensor input, Shape target);

    Tensor matmul(Tensor left, Tensor right);
}
```

前三种负责调整数据的逻辑组织方式，最后一种负责真正的矩阵乘法计算。

## 第十课：Tensor Operations 张量运算

### 10.1 Reshape：重新解释数据

假设存在一个 Tensor：

```java
Tensor a = Tensor.of(
        Shape.of(2, 3),
        new float[]{1, 2, 3, 4, 5, 6});
```

其逻辑结构为：

```text
[
    [1, 2, 3],
    [4, 5, 6]
]
```

执行：

```java
Tensor b = a.reshape(Shape.of(3, 2));
```

结果：

```text
[
    [1, 2],
    [3, 4],
    [5, 6]
]
```

底层元素顺序不变，只是逻辑形状变了。

Reshape 的核心约束是元素总数必须守恒：

```java
if (input.shape().numel() != target.numel()) {
    throw new IllegalArgumentException("Element count mismatch");
}
```

例如：

```java
// 合法
Shape(2, 3) -> Shape(6)
Shape(2, 3) -> Shape(3, 2)
Shape(2, 3) -> Shape(1, 6)

// 不合法
Shape(2, 3) -> Shape(4, 2)
```

对于连续存储的 Tensor，Reshape 可以只改 Shape 和 Stride，不复制底层数据：

```java title="cs336/Tensor.java"
Tensor reshape(Shape target) {

    if (shape.numel() != target.numel()) {
        throw new IllegalArgumentException("Element count mismatch");
    }

    return Tensor.view(data, target, contiguousStrides(target));
}
```

这里的 `view()` 是共享底层存储的构造方法，不是上一课那个会 `clone()` 数组的构造器。

所以在这种情况下，Reshape 几乎没有计算成本。注意「在这种情况下」——非连续的 Tensor 不一定能直接 view，这一点 10.2 会讲到。

### 10.2 Transpose：交换坐标轴

Transpose 和 Reshape 非常容易混淆。

仍然用同一个 Tensor：

```text
[
    [1, 2, 3],
    [4, 5, 6]
]
```

执行：

```java
Tensor b = a.transpose(0, 1);
```

得到：

```text
[
    [1, 4],
    [2, 5],
    [3, 6]
]
```

有意思的是，我们仍然不需要移动底层数据。

原始 Tensor：

```java
float[] data = {1, 2, 3, 4, 5, 6};

Shape shape = Shape.of(2, 3);

int[] strides = {3, 1};
```

Transpose 之后：

```java
Shape shape = Shape.of(3, 2);

int[] strides = {1, 3};
```

只交换 Shape 和 Stride 里对应的两个元素。

验证一下：

```java
// 原始 Tensor
a.get(1, 2);

// offset = 1 * 3 + 2 * 1
// data[5] = 6
```

```java
// 转置后的 Tensor
b.get(2, 1);

// offset = 2 * 1 + 1 * 3
// data[5] = 6
```

同一个 `data[5]`，两种坐标。所以 Transpose 可以这样实现：

```java title="cs336/Tensor.java"
Tensor transpose(int axisA, int axisB) {

    int[] newShape = shape.toArray();
    int[] newStrides = strides.clone();

    swap(newShape, axisA, axisB);
    swap(newStrides, axisA, axisB);

    return Tensor.view(data, Shape.of(newShape), newStrides);
}
```

这引出一个非常重要的概念：Contiguous（连续存储）与 Non-contiguous（非连续存储）。

Transpose 之后的 Tensor，逻辑遍历顺序与物理存储顺序不一致了。它会影响 GPU 访问数据的效率，也是后面算子优化的主要内容。

另外，非连续 Tensor 并不总能直接 Reshape 成目标形状——当目标形状需要一段连续内存时，就必须先复制并重排数据。这是「view 零成本」这条捷径第一次失效。

### 10.3 Broadcasting：广播

假设要执行矩阵加法：

```java
Tensor matrix; // Shape(2, 3)
Tensor bias;   // Shape(3)

Tensor result = matrix.add(bias);
```

两个 Shape 不一样，为什么可以相加？

因为支持 Broadcasting。Bias 在逻辑上被扩展到了矩阵的每一行。

广播遵循一个严格的规则：从最后一个轴开始对齐，对应轴长度必须相等，或者至少有一个为 1；缺失的前导轴视为长度 1。

| Shape A | Shape B | 输出 Shape |
| --- | --- | --- |
| (2, 3) | (3) | (2, 3) |
| (8, 1024, 512) | (512) | (8, 1024, 512) |
| (8, 1, 512) | (1, 1024, 512) | (8, 1024, 512) |
| (2, 3) | (2) | 不兼容 |

广播甚至不需要真正复制数据：

```java
float[] data = {10, 20, 30};

Shape shape = Shape.of(2, 3);

int[] strides = {0, 1};
```

注意第一个 Stride 是 0。

```java
tensor.get(0, 1);

// offset = 0 * 0 + 1 * 1
// 20
```

```java
tensor.get(1, 1);

// offset = 1 * 0 + 1 * 1
// 20
```

```sketch title="stride 0 就是「不动」" note="两行逻辑上各有三个元素，物理上只有三个 float。"
<svg viewBox="0 0 704 210">
  <rect class="panel" x="0" y="0" width="704" height="210" rx="10"/>
  <text class="caps" x="24" y="30">SHAPE(2, 3) · STRIDES {0, 1}</text>
  <g class="node plain"><rect x="24" y="50" width="56" height="40" rx="3"/><text class="mid" x="52" y="75">10</text></g>
  <g class="node plain"><rect x="80" y="50" width="56" height="40" rx="3"/><text class="mid" x="108" y="75">20</text></g>
  <g class="node plain"><rect x="136" y="50" width="56" height="40" rx="3"/><text class="mid" x="164" y="75">30</text></g>
  <g class="node plain"><rect x="24" y="100" width="56" height="40" rx="3"/><text class="mid" x="52" y="125">10</text></g>
  <g class="node plain"><rect x="80" y="100" width="56" height="40" rx="3"/><text class="mid" x="108" y="125">20</text></g>
  <g class="node plain"><rect x="136" y="100" width="56" height="40" rx="3"/><text class="mid" x="164" y="125">30</text></g>
  <text class="small" x="24" y="46">逻辑第 0 行</text>
  <text class="small" x="24" y="160">逻辑第 1 行</text>
  <path class="edge" d="M196 70 L322 88" marker-end="url(#arrow)"/>
  <path class="edge" d="M196 120 L322 104" marker-end="url(#arrow)"/>
  <g class="node teal"><rect x="330" y="76" width="58" height="40" rx="3"/><text class="mid" x="359" y="101">10</text></g>
  <g class="node teal"><rect x="388" y="76" width="58" height="40" rx="3"/><text class="mid" x="417" y="101">20</text></g>
  <g class="node teal"><rect x="446" y="76" width="58" height="40" rx="3"/><text class="mid" x="475" y="101">30</text></g>
  <text class="small" x="330" y="140">物理上只有这三个</text>
  <text class="small" x="330" y="160">两行读的是同一块内存</text>
</svg>
```

不论访问哪一行，都会读到相同的数据。这就是 Zero-stride Broadcasting。

代价也在这里：广播视图通常不应该被原地修改，因为多个逻辑位置可能引用同一个物理元素。写进 `(0,1)` 就等于写进了 `(1,1)`。

到这里应该能看出来：Shape 和 Stride 不只描述数组大小，它们定义了一套内存寻址系统。

### 10.4 Matmul：矩阵乘法

现在进入真正消耗算力的操作。

先定义一个严格的二维矩阵接口：

```java title="cs336/Matrix.java"
public interface Matrix {

    int rows();

    int columns();

    float get(int row, int column);
}
```

矩阵乘法：

```java
Matrix matmul(Matrix a, Matrix b);
```

类型约束为：

```java
a.columns() == b.rows()
```

输出形状：

```java
Shape.of(a.rows(), b.columns());
```

可以把它理解成这样的泛型签名：

```java
// 概念性类型签名，非合法 Java 泛型语法

Matrix<M, N> matmul(
    Matrix<M, K> a,
    Matrix<K, N> b
);
```

中间维度 `K` 必须相同，它会在乘加求和过程中被消去。

### 矩阵乘法逐元素模拟

取一对具体的小矩阵：

```java
float[][] A = {
    {1, 2, 3},
    {4, 5, 6}
}; // 2 × 3

float[][] B = {
    {1, 0},
    {0, 1},
    {1, 1}
}; // 3 × 2
```

输出矩阵中的每一个元素，都是 A 的一行与 B 的一列进行点积的结果：

```stats title="C[1][1] 是怎么算出来的" meta="A 的第 1 行 · B 的第 1 列" note="换一对下标就是换一对行和列，算法完全一样——这正是它能并行化的原因。"
## 取数
A 第 1 行 | 4, 5, 6 | 三个数
B 第 1 列 | 0, 1, 1 | 三个数
## 点积
C[1][1] | 11 | 4×0 + 5×1 + 6×1
```

完整结果是 `[[4, 5], [10, 11]]`。

朴素实现只有三层循环：

```java title="cs336/Matmul.java"
static float[][] matmul(Matrix a, Matrix b) {

    if (a.columns() != b.rows()) {
        throw new IllegalArgumentException("Incompatible matrix shapes");
    }

    int M = a.rows();
    int K = a.columns();
    int N = b.columns();

    float[][] output = new float[M][N];

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += a.get(i, k) * b.get(k, j);
            }

            output[i][j] = sum;
        }
    }

    return output;
}
```

计算复杂度：

```java
long multiplications = (long) M * N * K;

long additions = (long) M * N * (K - 1);

long flops = multiplications + additions;
```

工程上通常近似成：

```java
long flops = 2L * M * N * K;
```

这个运算被称为 GEMM（General Matrix Multiplication），是现代深度学习最主要的计算负载之一。

### 10.5 为什么 GPU 适合矩阵乘法？

观察刚才的代码：

```java
output[i][j] = ...;
```

输出矩阵的每个元素都可以独立计算。

于是可以把代码抽象成：

```java
parallelFor(0, M * N, index -> {

    int i = index / N;
    int j = index % N;

    output[i][j] = dot(a.row(i), b.column(j));
});
```

这意味着可以把大量计算任务同时交给 GPU。

不过这还不是高性能矩阵乘法。直接这么写会产生大量重复的内存读取——`b.get(k, j)` 每次都在跳着取数，缓存命中率很低。后面学 CUDA、Triton 时，我们会用 Tiling、共享内存和 Tensor Core 解决它。

CS336 第二讲那个「算术强度」就是在这里第一次变成真问题：算得再快，也不该让计算单元等内存。

### 10.6 重新实现 Linear Layer

回顾第四课：

```java
Vector forward(Vector input);
```

原来的 Linear Layer 一次只能处理一个 Token 的向量。

现在希望同时处理整个 Batch。假设：

```java
public record ModelConfig(
        int batchSize,
        int sequenceLength,
        int hiddenDim) {
}

ModelConfig config = new ModelConfig(8, 1024, 512);
```

输入 HiddenStates：

```java
Tensor input;

// Shape(8, 1024, 512)
```

先用 Reshape 把 Batch 和 Sequence 两个轴合并：

```java
Tensor flattened = input.reshape(Shape.of(8192, 512));
```

权重矩阵沿用第四课的存储约定：

```java
Tensor weight; // Shape(2048, 512)
Tensor bias;   // Shape(2048)
```

执行矩阵乘法：

```java
Tensor output = flattened.matmul(weight.transpose(0, 1));

// Shape(8192, 2048)
```

通过 Broadcasting 加入 Bias：

```java
output = output.add(bias);

// Shape(8192, 2048)
```

最后恢复 Batch 和 Sequence 两个轴：

```java
return output.reshape(Shape.of(8, 1024, 2048));
```

```mermaid title="一次 Linear Layer 调用" note="注意 weight 要转置：它的存储约定是 (output, input)，而 matmul 要的是 (input, output)。"
flowchart TD
  A["HiddenStates · 8 × 1024 × 512"] --> B["reshape → 8192 × 512"]
  B --> C["matmul · Wᵀ（512 × 2048）→ 8192 × 2048"]
  C --> D["+ bias（2048）→ 8192 × 2048"]
  D --> E["reshape → 8 × 1024 × 2048"]
```

一次 Linear Layer 调用，就完成了 8192 个 Token 的向量变换。

计算量约为：

```java
long flops = 2L * 8192 * 512 * 2048;

// 17_179_869_184 FLOPs
```

约 171.8 亿次浮点运算，仅仅是一个线性层的前向传播。

粗算一下规模：96 层、前向加反向按三倍算，一个 batch 就是 5 TFLOP 左右。这才是为什么「把循环写成 GEMM」值得专门做一门课。

这里的 Java 代码是用于推导的参考实现，省略了完整 Tensor API、存储管理及 GPU 后端。

### 10.7 一个尚未解决的问题

现在我们可以高效地对整个序列中的所有 Token 做线性变换了。

但是：

```java
Tensor output = linear.forward(input);
```

虽然一次处理了整个序列，每个 Token 的计算仍然是相互独立的。

```java
output.get(0, 5);  // 第 5 个位置的向量
output.get(0, 10); // 第 10 个位置的向量
```

第 5 个 Token 无法获取第 10 个 Token 的信息，反过来也一样。

MLP 同样没解决这个问题——它是逐位置独立的。

我们还缺少一种在 Token 之间传递信息的机制。

下一课正式进入 Self-Attention（自注意力机制）。先不引入 Q、K、V，而是从最简单的向量加权聚合开始，逐步推导为什么 Transformer 需要 Attention。
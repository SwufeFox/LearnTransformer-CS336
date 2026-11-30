---
title: 参数量不变，显存变成平方：用强类型 Java 重讲 CS336（十三）
description: 八个 Head 拼起来，QKV 加输出投影的参数量和一个 512 维单头完全相同；但 Attention Score 是 (B, H, T, T)，序列一长就按平方吃显存。一条 8192 的上下文，光这个中间张量就是 8 GiB。
date: 2026-12-12
category: CS336
tags:
  - Java
  - CS336
  - Multi-Head
  - Attention
---

上一课我们把 Attention 拆成三个独立投影：

```java
Query query = Wq.forward(input);
Key   key   = Wk.forward(input);
Value value = Wv.forward(input);
```

但单个 Head 对一个 Query 只能给出一组 `AttentionWeights`。

如果一个 Token 想同时按几种不同规则读上下文呢？

## 第十三课：Multi-Head Attention 多头注意力

### 13.1 为什么需要多个 Head？

考虑这样一句话：

```text
昨天，狐狸在森林里发现了一颗宝石。
```

对「发现」这个 Token 来说，不同的检索任务要关注不同位置。

```sketch title="一个 Token，三条读取路径" note="人为构造的示例。真实模型不会预先规定哪个 Head 负责哪种语义，也不保证它们形成清晰分工。"
<svg viewBox="0 0 704 210">
  <rect class="panel" x="0" y="0" width="704" height="210" rx="10"/>
  <text class="caps" x="24" y="26">ONE TOKEN · THREE READERS</text>
  <g class="node plain"><rect x="24" y="40" width="90" height="36" rx="4"/><text class="mid" x="69" y="63">昨天</text></g>
  <g class="node plain"><rect x="130" y="40" width="90" height="36" rx="4"/><text class="mid" x="175" y="63">狐狸</text></g>
  <g class="node plain"><rect x="236" y="40" width="130" height="36" rx="4"/><text class="mid" x="301" y="63">在森林里</text></g>
  <g class="node orange"><rect x="382" y="40" width="90" height="36" rx="4"/><text class="mid" x="427" y="63">发现</text></g>
  <g class="node plain"><rect x="488" y="40" width="130" height="36" rx="4"/><text class="mid" x="553" y="63">一颗宝石</text></g>
  <path class="edge" d="M427 80 L131 120" marker-end="url(#arrow)"/>
  <path class="edge" d="M427 80 L353 120" marker-end="url(#arrow)"/>
  <path class="edge" d="M427 80 L575 120" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="24" y="124" width="206" height="40" rx="4"/><text class="mid" x="127" y="149">Head 0 · 主语 → 狐狸</text></g>
  <g class="node teal"><rect x="250" y="124" width="206" height="40" rx="4"/><text class="mid" x="353" y="149">Head 1 · 时间 → 昨天</text></g>
  <g class="node violet"><rect x="476" y="124" width="206" height="40" rx="4"/><text class="mid" x="579" y="149">Head 2 · 地点 → 森林</text></g>
  <text class="small" x="24" y="192">同一个「发现」，三条互不干扰的加权聚合。</text>
</svg>
```

单头 Attention 只能算出一组聚合权重，多头则可以独立算出多组。

### 13.2 最朴素的多头实现

上一课那个 `AttentionHead` 是单 Query 版本：

```java
Vector retrieve(Query query, AttentionMemory memory);
```

这里要的是整个序列进、整个序列出的形状，换个名字，免得同一个接口有两种形状：

```java title="cs336/SequenceAttentionHead.java"
public interface SequenceAttentionHead {

    HiddenSequence forward(HiddenSequence input);
}
```

```java title="cs336/MultiHeadAttention.java"
public final class MultiHeadAttention {

    private final List<SequenceAttentionHead> heads;

    private final LinearLayer outputProjection;
}
```

每个 Head 都拥有独立的 Q、K、V 投影参数。

假设：

```java
int hiddenDim = 512;
int numHeads = 8;
int headDim = hiddenDim / numHeads;

// headDim == 64
```

单个 Head 的投影结构就是：

```java
LinearLayer Wq = new LinearLayer(512, 64);
LinearLayer Wk = new LinearLayer(512, 64);
LinearLayer Wv = new LinearLayer(512, 64);
```

注意：每个 Head 都能读到完整的 512 维输入，而不是只读其中的 64 维。

512 → 64 是可训练的线性投影，不是切片。

### 13.3 如何合并多个 Head？

每个 Head 返回一个 64 维向量：

```java
Vector head0; // Vector(64)
Vector head1; // Vector(64)
// ...
Vector head7; // Vector(64)
```

先把它们拼起来：

```java
Vector combined = concatenate(
        head0, head1, head2, head3,
        head4, head5, head6, head7);

// Vector(512)
```

拼接（Concatenation）只负责组织数据，不做数值混合。

所以还要一个可训练的 `LinearLayer`：

```java
LinearLayer Wo = new LinearLayer(512, 512);

Vector output = Wo.forward(combined);
```

这个 `Wo` 叫 Output Projection。

它让模型把不同 Head 提取的信息重新组合到同一个隐藏空间里。没有它，八个 Head 的输出只是并排放着，彼此还说不上话。

### 13.4 多头是否增加了参数量？

这是很重要的工程问题。

先忽略 Bias。

一个完整的 512 维单头 Attention：

```java
long parameters = 4L * 512 * 512;

// 1_048_576
```

包括 `Wq`、`Wk`、`Wv`、`Wo` 四个矩阵。

换成八个 64 维 Head：

```java
long qkvParameters = 8L * 3 * 512 * 64;
long outputParameters = 512L * 512;

long parameters = qkvParameters + outputParameters;

// 1_048_576
```

参数量竟然完全相同。

固定隐藏维度、只动 Head 数量：

```data title="512 维，Head 数从 1 到 32" bars="Score 元素（单样本）" mark="8" note="参数量一行没变；变的是每个 Head 的维度，以及显式 Score 矩阵的元素数。"
Heads | headDim | 参数量（无 Bias） | Score 元素（单样本）
1 | 512 | 1,048,576 | 1,048,576
2 | 256 | 1,048,576 | 2,097,152
4 | 128 | 1,048,576 | 4,194,304
8 | 64 | 1,048,576 | 8,388,608
16 | 32 | 1,048,576 | 16,777,216
32 | 16 | 1,048,576 | 33,554,432
```

所以 Head 不是越多越好。参数不变，但每多一个 Head，就多一整套 `T × T` 的分数要算、要存。

### 13.5 从对象列表到 Tensor

刚才的实现要维护一堆独立的 `LinearLayer` 对象。

GPU 更适合一次跑大矩阵乘法：

```java
// 合并设计
LinearLayer queryProjection = new LinearLayer(512, 512);
```

一次投影，再用 Reshape 把结果拆成多个 Head。

```java title="cs336/AttentionConfig.java"
public record AttentionConfig(
        int batchSize,
        int sequenceLength,
        int hiddenDim,
        int numHeads) {

    public AttentionConfig {
        if (hiddenDim % numHeads != 0) {
            throw new IllegalArgumentException(
                    "hiddenDim 必须能被 numHeads 整除：" + hiddenDim + " / " + numHeads);
        }
    }

    public int headDim() {
        return hiddenDim / numHeads;
    }
}

AttentionConfig config = new AttentionConfig(8, 1024, 512, 8);
```

接下来严格追踪 Shape。

#### Step 1：输入

```java
Tensor input;
// Shape(B, T, D) = Shape(8, 1024, 512)
```

| 符号 | Java 字段 | 值 |
| --- | --- | --- |
| B | batchSize | 8 |
| T | sequenceLength | 1024 |
| D | hiddenDim | 512 |
| H | numHeads | 8 |
| K | headDim | 64 |

#### Step 2：QKV 投影

```java
Tensor q = Wq.forward(input);
Tensor k = Wk.forward(input);
Tensor v = Wv.forward(input);
```

三个都是 `Shape(8, 1024, 512)`。

#### Step 3：拆分 Head

```java
q = q.reshape(Shape.of(8, 1024, 8, 64));
k = k.reshape(Shape.of(8, 1024, 8, 64));
v = v.reshape(Shape.of(8, 1024, 8, 64));

// Shape(B, T, D) → Shape(B, T, H, K)
```

#### Step 4：交换坐标轴

为了让每个 Head 独立做矩阵乘法，交换 Sequence 和 Head 两个轴：

```java
q = q.transpose(1, 2);
k = k.transpose(1, 2);
v = v.transpose(1, 2);

// Shape(B, H, T, K) = Shape(8, 8, 1024, 64)
```

此时每个 Batch 的每个 Head 都拿到一个独立的 `T × K` 矩阵。

这一步的 transpose 就是第十课那个「只换 stride、不搬数据」的转置——随后的 `matmul` 会逼它变成真正连续的布局。

### 13.6 批量计算 Attention

现在可以写 Transformer 里最核心的那几行：

```java
Tensor scores = q.matmul(k.transpose(-2, -1));

scores = scores.divide(Math.sqrt(config.headDim()));

scores = scores.add(causalMask);

Tensor weights = scores.softmax(-1);

Tensor result = weights.matmul(v);
```

约定负数轴编号从末尾开始，`matmul()` 支持批量矩阵乘法。

```mermaid title="两个 matmul 夹着一次 softmax" note="B 和 H 是批量轴，真正的矩阵运算发生在最后的两个维度上。"
flowchart LR
  Q["Q · (8, 8, 1024, 64)"] --> M1["matmul Kᵀ"]
  KT["Kᵀ · (8, 8, 64, 1024)"] --> M1
  M1 --> S["Scores · (8, 8, 1024, 1024)"]
  S --> SM["÷ √64 · 加因果掩码 · softmax(-1)"]
  SM --> W["Weights · (8, 8, 1024, 1024)"]
  W --> M2["matmul V"]
  V["V · (8, 8, 1024, 64)"] --> M2
  M2 --> R["Output · (8, 8, 1024, 64)"]
```

最后恢复原来的形状：

```java
result = result
        .transpose(1, 2)
        .contiguous()
        .reshape(Shape.of(8, 1024, 512));

return Wo.forward(result);
```

那个 `.contiguous()` 是第十课留下的债：`transpose(1, 2)` 之后张量不再连续，直接 `reshape` 会读错数据，必须先摊平。

到这里，标准 Multi-Head Attention 的前向就基本完整了。这里用的是教学版 Tensor API，暂时忽略参数初始化、Dropout、位置编码和 GPU 算子。

### 13.7 发现一个严重的显存问题

看中间那个变量：

```java
Tensor scores;

// Shape(B, H, T, T)
```

SequenceLength 为什么出现两次？

因为每个 Query 都要和所有位置的 Key 算一个分数。

这意味着 Attention Score 的元素数随序列长度平方增长：

```data title="B = 8，H = 8，BF16" bars="显存" note="只算这一个中间张量，不含权重、梯度、其他激活值和临时缓冲区。"
序列长度 | Score 元素 | 显存
1024 | 67,108,864 | 128 MiB
2048 | 268,435,456 | 512 MiB
4096 | 1,073,741,824 | 2 GiB
8192 | 4,294,967,296 | 8 GiB
```

序列翻倍，显存翻四倍。8192 的上下文，光这一个张量就是 8 GiB，还没开始算反向。

高效 Attention 算法不需要把这个矩阵完整写进显存——这就是 FlashAttention 要解决的核心问题。

下一课：Positional Encoding（位置编码）。

目前的 Attention 有了检索能力，也靠 Causal Mask 限定了读取范围，但点积本身不含位置或距离信息。
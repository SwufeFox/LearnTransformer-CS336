---
title: '不把 T×T 矩阵写进显存'
subtitle: 'Online Softmax 与 FlashAttention'
description: '手算在线 Softmax，推导分块精确 Attention 的前向与反向，以及 IO 优化的边界。'
---

朴素 Attention 的计算分成三步：先求 `QKᵀ`，再做 Softmax，最后乘上 `V`。中间产出的分数矩阵和权重矩阵都是巨大的 `T × T` 张量——还记得第十三章那个吃掉 8 GiB 显存的瓶颈吗？

上一章我们见识了 Tiling 与 Kernel Fusion 如何把中间结果留在片上、大幅砍掉 HBM 搬运。

FlashAttention 走的正是这条路：它既不需要更换模型目标，也不需要近似注意力分数，而是通过重新安排计算与内存读写的顺序，彻底免除了把 `T × T` 矩阵写回全局显存的开销。

## 27.1 Softmax 不能直接分块

既然普通矩阵乘法可以切块累加，为什么 Attention 之前一直拆不开？拦路虎是 Softmax：

```java
softmax(Vector.of(1, 2, 3, 4));
```

如果你把 `[1, 2, 3, 4]` 硬生生切成 `[1, 2]` 和 `[3, 4]` 两块，各自单独做一次 Softmax，结果会彻底算错：每一块自己的概率之和都是 `1`，拼在一起总和就变成了 `2`。

原因在于，Softmax 分母里的全局指数和必须看过整行所有元素才能算准；局部块算到一半时，并不知道后面还有多大的分数在等着。我们需要一种「可以一边流式读取、一边更新基准、还能在块间合并」的在线状态。

## 27.2 定义在线状态

把流式计算 Attention 所需的统计量打包进一个 record：

```java title="cs336/OnlineAttentionState.java"
public record OnlineAttentionState(
        double maxScore,
        double normalizer,
        Vector numerator) {
}
```

对于到目前为止已经扫描过的 Key，这三个字段分别跟踪：

- `maxScore`（记为 `m`）：目前已见过的最大分数，用来平移指数防止溢出。
- `normalizer`（记为 `l`）：以当前 `m` 为基准的所有 `exp(score - m)` 之和。
- `numerator`（记为 `u`）：这些指数权重乘上对应 Value 向量的累加和。

一颗 Key 都还没读时，初始状态把最大值设为负无穷，分母和分子都设为零：

```java
var state = new OnlineAttentionState(
        Double.NEGATIVE_INFINITY,
        0.0,
        Vector.zeros(valueDim));
```

当一条新分数 `score` 到来时，新的最大值变成 `m = Math.max(old.maxScore(), score)`。一旦指数基准从旧最大值换成了新的 `m`，过去攒下的 `normalizer` 和 `numerator` 就必须乘上修正系数 `exp(old.maxScore() - m)`，才能和当前这一步对齐到同一把尺子上：

```java title="cs336/OnlineAttention.java"
static OnlineAttentionState append(
        OnlineAttentionState old,
        double score,
        Vector value) {
    if (score == Double.NEGATIVE_INFINITY) {
        return old;
    }
    if (!Double.isFinite(score)) {
        throw new IllegalArgumentException();
    }

    double m = Math.max(old.maxScore(), score);
    double a = Math.exp(old.maxScore() - m);
    double b = Math.exp(score - m);

    return new OnlineAttentionState(
            m,
            a * old.normalizer() + b,
            old.numerator().multiply(a).add(value.multiply(b)));
}
```

全部扫描完成后，只要至少遇到过一个有效 `score`，最终输出就是 `numerator / normalizer`。需要注意一个边界：如果整行都被 mask 掉了（没有任何有效 Key），必须另行定义安全返回值，不能直接拿 `0 / 0` 去硬除。

## 27.3 手算一次

代两个具体数字进去算一遍，就会发现这个递推有多稳。

假设只有两项，分数分别为 `1` 和 `3`，对应的 `Value` 分别是 `10` 和 `20`。

读入第一项后，最大值 `m = 1`，归一化分母 `l = 1`，分子 `u = 10`。接着读入第二项 `score = 3`、`value = 20`，最大值更新为 `3`，旧项乘上修正因子 `a = exp(1 - 3) = exp(-2)` 后与新项合流：

```java
double a = Math.exp(-2);
double m = 3;
double l = a + 1;
double u = a * 10 + 20;
double output = u / l; // 18.80797078...
```

算出来的 `output` 在实数意义上与全量 Softmax 的加权结果完全相等——而且整个过程既没有提前保存第一项的概率，也不必预先知道整行的最大分数是多少。

## 27.4 从单元素推广到 tile

单元素能在线修正基准，成块的 tile 之间也遵循完全相同的合并规则。

假设两块各自算出了本地状态 `(m1, l1, u1)` 与 `(m2, l2, u2)`：合并时先取全局最大 `m = max(m1, m2)`，然后把两边的 `l` 和 `u` 各自乘上 `exp(m_i - m)` 再相加即可。若某块算出来的 `l == 0`，说明它没有任何有效贡献，直接返回另一块就好。

把这层合并放进双重分块循环，就得到了 FlashAttention 前向的核心骨架：

```java
for (QueryTile qt : queryTiles) {
    OnlineState[] states = initializePerQuery(qt);
    for (KeyValueTile kv : permittedTiles(qt)) {
        Tile scores = dot(qt, kv.keys());
        applyScaleAndCausalMask(scores);
        mergeTile(states, scores, kv.values());
    }
    writeOutput(normalize(states));
}
```

```mermaid title="每个 Query tile 在片上维护状态"
flowchart LR
  A["Q tile"] --> C["score tile"]
  B["K tile"] --> C
  C --> E["更新 m,l,u"]
  D["V tile"] --> E
  E --> F["下一 KV tile"] --> C
  E --> G["输出 u/l"]
```

写分块循环时有两个容易忽略的约束：

- **因果掩码的处理**：Causal Attention 可以直接跳过完全落在未来位置的 KV tile；但跨越对角线的边界 tile 依然必须逐元素做 mask。
- **逐行独立归一化**：每个 Query 行都各自维护一套独立的 `(m, l, u)` 状态，绝对不能让多行共享同一个分母。

## 27.5 Backward 如何不保存 T×T？

前向终于把 `T × T` 矩阵省掉了，那反向传播算梯度时怎么办？总不能因为反向要用到注意力权重，又倒回去把整张大表存下来吧？

答案和第 23 章的重计算一脉相承。对每一行 Query，前向算完之后只额外保存两样极小的信息——最终输出 `O` 以及对数归一化常数 `lse`（log-sum-exp）：

```java
double lse = state.maxScore() + Math.log(state.normalizer());
```

反向传播时，只要在片上把当前块的一小片分数 `score` 重新算一遍，就能当场恢复出它精确的 Softmax 概率 `p`：

```java
double p = Math.exp(score - lse);
```

接下来看每条梯度的来历。设上游传回来的输出梯度为 `dO`，第 `j` 个 Value 对输出 `O` 的贡献是 `p_j * V_j`：

- Value 的梯度可以直接累加：`dV_j += p_j * dO`。
- 概率权重自己的梯度是点积：`dp_j = dot(dO, V_j)`。
- 套用 Softmax 的导数，分数梯度为 `ds_j = p_j * (dp_j - sum_k p_k * dp_k)`；而括号后面那个求和项 `sum_k p_k * dp_k`，展开后刚好就等于 `dot(dO, O)`（代码里记成 `delta`）！

把这套单行反向规则写成 Java 规格：

```java title="cs336/AttentionBackwardRow.java"
void backwardRow(
        Vector q,
        Vector[] keys,
        Vector[] values,
        Vector output,
        Vector gradOutput,
        double lse,
        double scale) {
    double delta = dot(gradOutput, output);

    for (int j : validKeyIndices()) {
        double score = dot(q, keys[j]) * scale;
        double p = Math.exp(score - lse);
        double ds = p * (dot(gradOutput, values[j]) - delta);

        gradV[j].addInPlace(gradOutput.multiply(p));
        gradQ.addInPlace(keys[j].multiply(ds * scale));
        gradK[j].addInPlace(q.multiply(ds * scale));
    }
}
```

这段规格说明解释了为什么仅仅保存 `lse` 和 `O` 就能按块恢复全套梯度。但到了真实的设备 kernel 里，还有一关必须解决：多个 Query tile 会同时算出对同一块 `dK` 和 `dV` 的贡献，必须妥善安排块间归约或同步，不能让不同并行线程块直接竞争写入同一块地址。

## 27.6 FlashAttention-2 优化了什么？

如果把版本演进放在一起看，各自的发力点非常清楚：

- **FlashAttention-1** 通过分块与在线归一化，首次避免了把整个分数矩阵和概率矩阵物化到 HBM。
- **FlashAttention-2** 在此基础上进一步改善了并行任务划分，减少非矩阵运算的开销，并提高了长序列场景下跨计算单元的并行度。

两者都是 IO 与 kernel 实现层面的改进，并没有提出新的语言模型目标。先看一看免掉整张分数矩阵能省多少显存：

```data title="只看显式 Attention 分数矩阵（B=1,H=8,BF16）" bars="MiB"
T | MiB
1024 | 16
2048 | 64
4096 | 256
8192 | 1024
```

当然，省掉的是这张平方级中间矩阵；`QKV` 输入、输出 `O` 与每行统计量依然占用显存，片上 tile 工作区也仍然存在。把朴素实现和 FlashAttention 的核心账目并排对比：

| 项目 | 朴素 | FlashAttention |
| --- | --- | --- |
| 固定 headDim 的计算阶 | O(T²) | O(T²) |
| 全局 score/weight 物化 | 需要 | 不需要 |
| 数学结果 | 精确 | 精确，舍入顺序不同 |

## 27.7 练习：怎样验收真正的 Triton 实现

当你真正动手去写 Triton kernel 时，验收永远从数值对齐开始：

```java
assertClose(
        referenceAttention(q, k, v, mask),
        tiledAttention(q, k, v, mask),
        tolerance);
```

完整的验收清单应当覆盖以下几项：

- 分别核对前向输出、`lse` 以及反向的 `dQ`、`dK`、`dV`。
- 覆盖因果掩码、不能被 tile 整除的序列长度、不同 `dtype`、极端大/小分数，以及 `T = 1` 的单 Token 情形。
- 小张量场景下，用 FP64 参考实现和有限差分校验梯度。
- 全部数值校验通过之后，再去 profile 峰值显存和端到端耗时——永远不要拿「能跑」当成正确性的证据。

本章实现了核心在线递推与反向规则，是编写 FlashAttention kernel 的数学和接口基础，不冒充 CS336 作业的完整 Triton 后端。参考 [FlashAttention](https://arxiv.org/abs/2205.14135) 与 [FlashAttention-2](https://arxiv.org/abs/2307.08691)。

下一章：改变 Attention 的内部结构，减少 KV 缓存或者直接限制匹配范围。

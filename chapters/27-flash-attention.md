---
title: '不把 T×T 矩阵写进显存'
subtitle: 'Online Softmax 与 FlashAttention'
description: '手算在线 Softmax，推导分块精确 Attention 的前向与反向，以及 IO 优化的边界。'
---

朴素 Attention 先求 QKᵀ，再 Softmax，再乘 V。分数和权重是 T×T 张量。FlashAttention 不需要更换模型目标，也不需要近似这些分数；它重新安排计算与内存读写的顺序。

## 27.1 Softmax 不能直接分块

```java
softmax(Vector.of(1,2,3,4));
```

如果分别对 [1,2] 和 [3,4] 做 Softmax，每块概率和都是 1，拼起来变成 2。原因是全局指数和没有被共享。

我们需要一个可以合并局部结果的状态。

## 27.2 定义在线状态

```java title="cs336/OnlineAttentionState.java"
public record OnlineAttentionState(
    double maxScore,
    double normalizer,
    Vector numerator
) {}
```

对于已经读过的 Key，maxScore 保存最大分数 m；normalizer 保存所有 exp(score-m) 的和；numerator 保存这些指数权重乘 Value 的和。

初始状态：

```java
var state = new OnlineAttentionState(
    Double.NEGATIVE_INFINITY, 0.0, Vector.zeros(valueDim));
```

新分数 s 到来时，新的最大值 mNew = max(m,s)。旧指数基准变了，所以必须将旧状态乘上 exp(m-mNew)。

```java title="cs336/OnlineAttention.java"
static OnlineAttentionState append(OnlineAttentionState old,
                                    double score, Vector value) {
    if (score == Double.NEGATIVE_INFINITY) return old;
    if (!Double.isFinite(score)) throw new IllegalArgumentException();
    double m = Math.max(old.maxScore(), score);
    double a = Math.exp(old.maxScore() - m);
    double b = Math.exp(score - m);
    return new OnlineAttentionState(m,
        a * old.normalizer() + b,
        old.numerator().multiply(a).add(value.multiply(b)));
}
```

如果至少有一个有效 score，最终输出是 numerator / normalizer。完全 mask 的行需另行定义行为，不能直接执行 0/0。

## 27.3 手算一次

两个 score 为 1 和 3，Value 为 10 和 20。读入第一项后：m=1，l=1，u=10。

```java
double a = Math.exp(-2);
double m = 3;
double l = a + 1;
double u = a * 10 + 20;
double output = u / l; // 18.80797078...
```

它与全量 Softmax 的加权结果相同（实数意义上）。不需要保存第一项的概率，也不需要预先知道最大分数。

## 27.4 从单元素推广到 tile

两块各自拥有状态 (m1,l1,u1) 与 (m2,l2,u2)，合并时使用 m=max(m1,m2)，将各自的 l、u 按 exp(mi-m) 缩放后相加。若某块 l=0，它是空贡献，直接返回另一块即可。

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

因果 Attention 可跳过完全落在未来的 tile；跨越对角线的 tile 仍须逐元素 mask。每个 Query 行拥有独立的归一化状态，不可将所有行用一个分母。

## 27.5 Backward 如何不保存 T×T？

对某一行，保存输出 O 和 log-sum-exp：

```java
double lse = state.maxScore() + Math.log(state.normalizer());
```

重算某个 score tile 时，就能恢复其概率：

```java
double p = Math.exp(score - lse);
```

设输出梯度为 dO，单个 Value 对 O 的贡献为 pV。于是 dV += p*dO；概率梯度 dp = dot(dO,V)。Softmax 的反向为 ds_j = p_j * (dp_j - sum_k p_k*dp_k)。注意后面那个和正好等于 dot(dO,O)。

```java title="cs336/AttentionBackwardRow.java"
void backwardRow(Vector q, Vector[] keys, Vector[] values,
                 Vector output, Vector gradOutput,
                 double lse, double scale) {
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

这段规格显示为什么保存 LSE 和 O 就可以按块恢复梯度。真实设备 kernel 必须安排多个 Query tile 对同一 dK/dV 的贡献归约；不能任意并行写同一地址。

## 27.6 FlashAttention-2 优化了什么？

FlashAttention-1 通过分块与在线归一化避免将整个分数、概率矩阵物化到 HBM。FlashAttention-2 继续改善并行工作划分，减少非矩阵操作，并提高长序列场景的并行度。这些是 IO 和 kernel 实现的改进，而不是新的语言模型目标。

```data title="只看显式 Attention 分数矩阵（B=1,H=8,BF16）" bars="MiB"
T | MiB
1024 | 16
2048 | 64
4096 | 256
8192 | 1024
```

FlashAttention 不需要保留这张全矩阵；QKV、输出与每行统计量仍然占空间，且 tile 工作区也存在。

| 项目 | 朴素 | FlashAttention |
| --- | --- | --- |
| 固定 headDim 的计算阶 | O(T²) | O(T²) |
| 全局 score/weight 物化 | 需要 | 不需要 |
| 数学结果 | 精确 | 精确，舍入顺序不同 |

## 27.7 练习：怎样验收真正的 Triton 实现

```java
assertClose(referenceAttention(q,k,v,mask),
            tiledAttention(q,k,v,mask), tolerance);
```

分别校验输出、LSE 和 dQ/dK/dV；覆盖 causal、非整齐 tile、不同 dtype、极端分数、单 Token。小张量使用 FP64 参考和有限差分校验梯度。通过后再 profile 峰值显存和端到端耗时。不要以「能跑」作为正确性证据。

本章实现了核心在线递推与反向规则，是编写 FlashAttention kernel 的数学和接口基础，不冒充 CS336 作业的完整 Triton 后端。参考 [FlashAttention](https://arxiv.org/abs/2205.14135) 与 [FlashAttention-2](https://arxiv.org/abs/2307.08691)。

下一章：改变 Attention 的内部结构，减少 KV 缓存或者直接限制匹配范围。

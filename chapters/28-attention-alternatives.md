---
title: '不是每个 Query 都需要一份独立的 KV'
subtitle: 'GQA、MQA、滑窗与线性注意力'
description: '严格区分 Query 数、KV 数、上下文感受野与状态复杂度，比较几种注意力变体。'
---

FlashAttention 让全局 Attention 在显存和 IO 上跑得更快了，但它一次注意力匹配也没有少算。

如果我们允许动一动 Attention 本身的架构设计，还可以沿着三条不同的路做减法：少建几套 KV 投影、收窄每个词向前看的窗口范围，或者干脆改写打分与聚合函数本身。

## 28.1 把 Head 数量拆成两个字段

在标准的多头注意力（MHA）里，我们默认 Query、Key 和 Value 拥有完全相同的头数。只要把这份配置拆成 `queryHeads` 和 `kvHeads` 两个独立字段，三种常见注意力结构就能收进同一个类型里：

```java title="cs336/AttentionConfig.java"
public record AttentionConfig(
        int hiddenDim,
        int queryHeads,
        int kvHeads,
        int headDim) {

    public AttentionConfig {
        if (hiddenDim <= 0 || queryHeads <= 0 || kvHeads <= 0
                || headDim <= 0 || queryHeads % kvHeads != 0) {
            throw new IllegalArgumentException();
        }
    }

    int kvHeadOf(int q) {
        if (q < 0 || q >= queryHeads) {
            throw new IndexOutOfBoundsException();
        }
        return q / (queryHeads / kvHeads);
    }
}
```

同一个 `AttentionConfig`，随 `kvHeads` 取值不同就对应三种经典变体：

- **MHA（Multi-Head Attention）**：`Hq = Hkv`，每个 Query Head 都配有一套专属的 Key 和 Value。
- **MQA（Multi-Query Attention）**：`Hkv = 1`，所有 Query Head 共用同一套 Key 和 Value。
- **GQA（Grouped-Query Attention）**：折中方案，把 `queryHeads` 平均分成 `kvHeads` 组，同一组内的多个 Query 共享一套 KV。

举个例子，当有 `8` 个 Query Head 和 `2` 组 KV Head 时，前四个 Query 映射到第 `0` 组 KV，后四个映射到第 `1` 组：

```java
var config = new AttentionConfig(512, 8, 2, 64);
config.kvHeadOf(3); // 0
config.kvHeadOf(4); // 1
```

```mermaid title="八个 Query Head 共用两组 KV"
flowchart LR
  Q0["Q0 Q1 Q2 Q3"] --> K0["K0,V0"]
  Q1["Q4 Q5 Q6 Q7"] --> K1["K1,V1"]
```

这里有一个极易混淆的概念：GQA 和 MQA 共享的是「供读取的 K 和 V 表示」，而不是共享注意力权重。每个 Query 依然各自算自己的点积分数、做自己的 Softmax 和加权聚合，互不代替。

## 28.2 参数与形状

拆出 `kvHeads` 之后，三个输入投影矩阵产出的张量宽度随之分开：

```java
Tensor q = Wq.forward(x); // [B, T, Hq * d]
Tensor k = Wk.forward(x); // [B, T, Hkv * d]
Tensor v = Wv.forward(x); // [B, T, Hkv * d]
```

算一笔静态参数账（以无偏置投影为例）：QKV 三个投影的参数量是 `hiddenDim × headDim × (Hq + 2 × Hkv)`，输出投影仍然是 `hiddenDim × headDim × Hq`。当满足 `hiddenDim = Hq × headDim` 时，标准 MHA 的四个矩阵合计 `4D²` 参数；换成 GQA 后，就实打实省掉了两组 KV 投影的相应宽度。

## 28.3 KV Cache 的账

不过，真正推动 GQA 和 MQA 成为现代大模型标配的，并不是上面那点权重参数，而是推理阶段不断膨胀的历史 KV Cache：

```java title="cs336/KvMemory.java"
long cacheBytes(
        int layers,
        int batch,
        int seq,
        int kvHeads,
        int headDim,
        DType dtype) {
    return 2L * layers * batch * seq * kvHeads * headDim * dtype.bytes;
}
```

代入一组典型长上下文推理配置：`32` 层、`batch = 1`、`8192` 个 Token、`headDim = 128`、精度 BF16，仅历史 K/V 的存储账目如下：

```data title="仅历史 K/V 的存储" bars="MiB"
架构 | Query Heads | KV Heads | MiB
MHA | 32 | 32 | 4096
GQA | 32 | 8 | 1024
MQA | 32 | 1 | 128
```

GQA 把 KV Cache 直接砍成 MHA 的四分之一（`1024 MiB`），MQA 更是只剩 `128 MiB`。

但工程实现时要盯紧一条细节：KV 虽然只存了 `kvHeads` 份，所有 `32` 个 Query 依然都要读取各自对应的那份 KV。真正的设备 kernel 应当在片上读取阶段复用这份 KV，千万不要为了调用方便而在显存里把 KV 物理复制成 `32` 份——那样等于把省下来的空间和显存带宽全丢回去了。

## 28.4 Sliding Window Attention

减少 KV 头数缩的是「每个 Token 的存储宽度」；另一条路则是直接限制每个 Query 能回头看多远——也就是 **Sliding Window Attention（滑动窗口注意力）**：

```java title="cs336/AttentionPolicy.java"
public interface AttentionPolicy {

    boolean allows(int queryPosition, int keyPosition);
}

public record SlidingWindow(int width) implements AttentionPolicy {

    public SlidingWindow {
        if (width <= 0) {
            throw new IllegalArgumentException();
        }
    }

    public boolean allows(int q, int k) {
        return k <= q && q - k < width;
    }
}
```

在滑动窗口策略下，每个位置最多只往前读取 `width`（记为 `W`）个 Token。它的收益与代价值得分开看清：

- **计算与缓存收益**：只要 kernel 在调度时真正跳过窗口外的无效匹配，时间复杂度就会从 `O(T²)` 降到约 `O(TW)`——而不是先算出整张 `T²` 分数再靠 mask 遮掉大部分。在因果推理中，局部层的 KV Cache 也可以相应地只保留最近 `W` 步的滚动窗口。
- **视野受限与多层叠加**：一个窗口宽度为 `4` 的单层模型，确实无法从位置 `20` 直接读取位置 `0`。虽然多层堆叠能逐步扩大间接感受野（每多一层最多再向后延伸 `W - 1` 个位置），但这并不保证所有远距离细节都能完整保留下来。因此，工程上常见把局部滑窗层与全局注意力层交替混用的折中设计。

## 28.5 Linear Attention 为什么可能线性？

前面几种做法都还保留着 Softmax。如果我们连 Softmax 也换掉，还能解锁什么性质？

没有 Softmax 的时候，矩阵乘法结合律允许我们把 `(QKᵀ)V` 重新加括号写成 `Q(KᵀV)`。这一步改写非常关键：后者可以先将全部历史 Key 与 Value 聚合成一个固定大小的全局矩阵 `KᵀV`，新 Query 到来时直接读取这个状态即可，彻底摆脱 `T × T` 中间矩阵。遗憾的是，标准 Softmax 刚好夹在 `QKᵀ` 外面，把这条路堵死了。

Linear Attention 的想法是：改用一个可分解的正值特征映射 `phi`，令任意两位置间的匹配权重正比于 `dot(phi(q), phi(k))`，从而重新拿回结合律：

```java title="cs336/LinearAttentionState.java"
public record LinearAttentionState(Matrix keyValueSum, Vector keySum) {
}

LinearAttentionState append(
        LinearAttentionState s,
        Vector key,
        Vector value) {
    return new LinearAttentionState(
            s.keyValueSum().add(outer(key, value)),
            s.keySum().add(key));
}

Vector read(LinearAttentionState s, Vector query) {
    double denominator = dot(query, s.keySum());
    if (denominator <= 0) {
        throw new ArithmeticException();
    }
    return matvecTranspose(s.keyValueSum(), query).divide(denominator);
}
```

这段规格默认输入的 `key` 和 `query` 已经过 `phi` 映射，状态里持续累积着键-值外积之和与键向量之和。处理因果序列时，每一步先 `append` 当前 Token 的 KV，再 `read` 当前 Query 的输出。

当特征维度 `r` 和 `valueDim` 固定时，历史状态的大小始终是 `r × valueDim + r`，完全不随上下文长度增加，每一步更新和读取的成本也是固定的。

但务必清醒：Linear Attention 不是标准 Attention 的无损恒等变换。有限维的特征函数 `phi` 通常不能精确实现 `exp(q · k)`，模型精准检索与记忆的能力已经发生了改变——有的研究用它近似原始注意力核，另一些则干脆把它当作一种全新的序列混合算子来训练。

## 28.6 怎样比较架构

把本章和上一章的几种方案并排放在一起，各自「砍掉了什么」以及「不保证什么」一目了然：

| 方法 | 主要降低 | 不保证的事情 |
| --- | --- | --- |
| FlashAttention | 全局内存 IO | 不消除全局二次匹配 |
| GQA / MQA | KV 参数和缓存 | 不保证精度与 MHA 相同 |
| Sliding Window | 匹配数和局部缓存 | 不保证远处信息可恢复 |
| Linear Attention | 随长度增长的状态/计算 | 不保证等价于 Softmax |

比较不同注意力架构时，必须把它们放进同一个实验标尺：相同的训练预算、数据配方、序列长度分布和评估任务，并且单独报告 prefill 吞吐、decode 吞吐以及真实显存占用，而不能只看参数量或纸面复杂度下结论。

参考 [MQA](https://arxiv.org/abs/1911.02150)、[GQA](https://arxiv.org/abs/2305.13245)、[Linear Transformers](https://arxiv.org/abs/2006.16236)。

下一章：FFN 占据了 Dense Transformer 大部分的参数和算力；能不能把总参数继续做大，却不让每个 Token 都经过全部参数？

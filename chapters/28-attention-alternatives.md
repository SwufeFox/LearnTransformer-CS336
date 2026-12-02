---
title: '不是每个 Query 都需要一份独立的 KV'
subtitle: 'GQA、MQA、滑窗与线性注意力'
description: '严格区分 Query 数、KV 数、上下文感受野与状态复杂度，比较几种注意力变体。'
---

FlashAttention 让全局 Attention 更高效地运行，但没有减少它的匹配数。如果我们允许调整架构，还可以改变 KV 投影数、读取范围或匹配函数。

## 28.1 把 Head 数量拆成两个字段

```java title="cs336/AttentionConfig.java"
public record AttentionConfig(int hiddenDim, int queryHeads,
                             int kvHeads, int headDim) {
    public AttentionConfig {
        if (hiddenDim <= 0 || queryHeads <= 0 || kvHeads <= 0 ||
            headDim <= 0 || queryHeads % kvHeads != 0)
            throw new IllegalArgumentException();
    }
    int kvHeadOf(int q) {
        if (q < 0 || q >= queryHeads) throw new IndexOutOfBoundsException();
        return q / (queryHeads / kvHeads);
    }
}
```

标准 MHA 中 Hq=Hkv。MQA 中 Hkv=1。GQA 则把 Query Heads 分组，每组共用一套 K/V。

```java
var config = new AttentionConfig(512,8,2,64);
config.kvHeadOf(3); // 0
config.kvHeadOf(4); // 1
```

```mermaid title="八个 Query Head 共用两组 KV"
flowchart LR
  Q0["Q0 Q1 Q2 Q3"] --> K0["K0,V0"]
  Q1["Q4 Q5 Q6 Q7"] --> K1["K1,V1"]
```

每个 Query 仍计算自己的 scores 和聚合，不是共享 AttentionWeights。共享的是供读取的表示。

## 28.2 参数与形状

```java
Tensor q = Wq.forward(x); // [B,T,Hq*d]
Tensor k = Wk.forward(x); // [B,T,Hkv*d]
Tensor v = Wv.forward(x); // [B,T,Hkv*d]
```

无偏置投影的参数量为 hiddenDim×headDim×(Hq+2Hkv)，输出投影为 hiddenDim×headDim×Hq。若 hiddenDim=Hq×headDim，MHA 的总数为 4D²，GQA 则少了两组 KV 的宽度。

## 28.3 KV Cache 的账

```java title="cs336/KvMemory.java"
long cacheBytes(int layers,int batch,int seq,int kvHeads,
                int headDim,DType dtype) {
    return 2L*layers*batch*seq*kvHeads*headDim*dtype.bytes;
}
```

32 层，batch=1，8192 Token，headDim=128，BF16：

```data title="仅历史 K/V 的存储" bars="MiB"
架构 | Query Heads | KV Heads | MiB
MHA | 32 | 32 | 4096
GQA | 32 | 8 | 1024
MQA | 32 | 1 | 128
```

GQA 的 KV Cache 是 MHA 的四分之一，但所有 32 个 Query 仍要读取对应 KV。真实 kernel 应在读取阶段复用 KV，不要将 KV 物理复制为 32 份。

## 28.4 Sliding Window Attention

```java title="cs336/AttentionPolicy.java"
public interface AttentionPolicy {
    boolean allows(int queryPosition,int keyPosition);
}
public record SlidingWindow(int width) implements AttentionPolicy {
    public SlidingWindow {
        if (width <= 0) throw new IllegalArgumentException();
    }
    public boolean allows(int q,int k) {
        return k <= q && q-k < width;
    }
}
```

每个位置最多读取 W 个 Token。若 kernel 真正跳过无效匹配，复杂度约 O(TW)，而不是构造 T² 再把大部分遮掉。因果模型的局部 KV Cache 也可以使用滚动窗口。

但一个宽度 4 的单层模型无法直接从位置 20 读取位置 0。多层能扩大间接感受野（每层最多再扩 W-1 个位置），不能保证保留所有远处信息。混合局部层和全局层是一种折中。

## 28.5 Linear Attention 为什么可能线性？

如果没有 Softmax，矩阵乘法结合律允许把 (QKᵀ)V 写为 Q(KᵀV)。后者先聚合所有历史，再读出结果。但标准 Softmax 夹在中间，不能随意改括号。

考虑改用一个可分解的正值特征函数 phi，使匹配权重与 dot(phi(q),phi(k)) 成正比。

```java title="cs336/LinearAttentionState.java"
public record LinearAttentionState(Matrix keyValueSum, Vector keySum) {}

LinearAttentionState append(LinearAttentionState s,Vector key,Vector value) {
    return new LinearAttentionState(
        s.keyValueSum().add(outer(key,value)),
        s.keySum().add(key));
}
Vector read(LinearAttentionState s,Vector query) {
    double denominator = dot(query,s.keySum());
    if (denominator <= 0) throw new ArithmeticException();
    return matvecTranspose(s.keyValueSum(),query).divide(denominator);
}
```

这里输入 key/query 已经过 phi 映射，状态是累积外积与累积 key。对因果序列先 append 再 read。固定映射维度 r 与 valueDim 时，历史状态为 r×valueDim+r，不随上下文长度增加；每步更新和读取有固定规模。

这不是标准 Attention 的无损恒等变换。有限维 phi 通常不能精确实现 exp(q·k)，模型的匹配和记忆能力已经改变。某些方法近似原始 kernel，另一些训练新的序列算子。

## 28.6 怎样比较架构

| 方法 | 主要降低 | 不保证的事情 |
| --- | --- | --- |
| FlashAttention | 全局内存 IO | 不消除全局二次匹配 |
| GQA / MQA | KV 参数和缓存 | 不保证精度与 MHA 相同 |
| Sliding Window | 匹配数和局部缓存 | 不保证远处信息可恢复 |
| Linear Attention | 随长度增长的状态/计算 | 不保证等价于 Softmax |

要在相同训练预算、数据、序列长度分布、评估任务下比较，并单独报告 prefill/decode 吞吐和显存，而不是只比较参数量或理论复杂度。

参考 [MQA](https://arxiv.org/abs/1911.02150)、[GQA](https://arxiv.org/abs/2305.13245)、[Linear Transformers](https://arxiv.org/abs/2006.16236)。

下一章：FFN 占据 Dense Transformer 大部分参数；能不能增加参数却不让每个 Token 经过全部参数？

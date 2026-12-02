---
title: '已经算过的历史，为什么还要再算？'
subtitle: 'KV Cache 与增量自回归推理'
description: '从因果注意力的不变性推导缓存历史 K/V，追踪增量计算的位置和缓存生命周期。'
---

我们最早的生成循环每生成一个 Token，就把完整上下文再次送进模型。这非常浪费。因果 Attention 提供了一个重要性质：追加未来 Token 不会改变已经计算好的过去 HiddenStates。

## 37.1 从因果约束推导缓存

若模型处于确定性的 inference 模式，在没有重新截断或改变 position 的情况下，位置 i 的表示只依赖位置 0…i。因此未来 Token 追加以后，过去的 K、V 不变。

```java
TokenSequence prefix = tokenize("我 喜欢");
TokenSequence extended = prefix.append(tokenId("狐狸"));
```

对任意已存在的位置，原前向和扩展前向对应层的 KV 数学上相同（浮点 kernel 选择可能造成微小差异）。这个结论不适用于任意双向 Encoder，也不适用于训练时不断更新参数的模型。

## 37.2 缓存属于每一层

```java title="cs336/LayerKvCache.java"
public record LayerKvCache(Tensor keys,Tensor values,int length) {
    // 逻辑形状 [B,Hkv,T,headDim]
}
public record ModelKvCache(List<LayerKvCache> layers, int nextPosition) {}
public record DecodeResult(TokenLogits logits, ModelKvCache cache) {}
```

缓存不是保存最终输出的一张表，而是每一层 Attention 使用的 K 和 V。下一层的 K/V 来自该层自己的输入，不能共用上一层的历史缓存。

## 37.3 Prefill 一次，Decode 多次

```java title="cs336/IncrementalModel.java"
interface IncrementalModel {
    DecodeResult prefill(TokenSequence prompt);
    DecodeResult decode(TokenId newToken, ModelKvCache past);
}
```

Prefill 接收完整 prompt，在所有层写入 K/V，返回最后一个位置的 Logits。随后抽样得到的新 Token 还没有写入缓存，必须先作为 decode 输入，才能产生再下一个 Token 的概率。

```java
DecodeResult state = model.prefill(prompt);
for (int i = 0; i < maxNewTokens; i++) {
    TokenId next = sampler.sample(state.logits());
    output.append(next);
    if (next.equals(eos) || i+1 == maxNewTokens) break;
    state = model.decode(next,state.cache());
}
```

返回的 cache 在最后一个采样 Token 尚未 decode 的情况下落后一位；若要在下一轮对话继续复用，需要将尚未处理的 Token 再送入模型。这是工程上常见的 off-by-one 问题。

## 37.4 单层 Decode 做了什么？

```java
Tensor q = splitHeads(Wq.forward(newHidden)); // [B,Hq,1,d]
Tensor k = splitKvHeads(Wk.forward(newHidden)); // [B,Hkv,1,d]
Tensor v = splitKvHeads(Wv.forward(newHidden));

q = rope.apply(q, absolutePosition);
k = rope.apply(k, absolutePosition);

cache.append(k,v);
Tensor output = attention(q,cache.keys(),cache.values());
```

这里缓存的是已完成 RoPE 的 K 与 V，下一轮不能再次旋转旧 K。Query 长度为 1、Key 长度为历史加 1，因此允许该新 Query 读取所有已有 Key（另有 padding 或窗口限制时需处理）。不能直接使用一个未考虑 pastLength 偏移的方形 causal mask。

## 37.5 计算量到底省了多少？

忽略隐藏维度的常量，假设从长度 0 生成 T 个 Token。每步完整重算 Attention 需要约 O(t²)，累计 O(T³)；缓存后每次只计算一个新 Query 与 t 个 Key 的匹配，累计 O(T²)。线性层从每步处理 t 个 Token 变为只处理 1 个，累计从 O(T²) 降到 O(T)。

```data title="假设生成 4 个 Token 的匹配位置数（因果有效项）"
历史长度 t | 整段重新计算 | 新 Query 增量
1 | 1 | 1
2 | 3 | 2
3 | 6 | 3
4 | 10 | 4
```

实际有 prompt、batch 和矩阵 kernel，不能直接把理论阶数比当成真实加速倍数。KV 仍然需要随着上下文增长被读取。

## 37.6 缓存显存公式

```java
long cacheBytes(int layers,int batch,int positions,
    int kvHeads,int headDim,DType dtype) {
    return 2L*layers*batch*positions*kvHeads*headDim*dtype.bytes;
}
```

32 层、8 个 KV Head、128 headDim、BF16，每 Token 每序列需要 131072 字节（128 KiB）。4096 Token 占 512 MiB，16 条同长请求占 8 GiB。权重存储与 KV Cache 是两个不同预算。

## 37.7 不要每次 append 都复制历史

```java title="cs336/KvStorage.java"
public interface KvStorage {
    int length();
    int capacity();
    void append(Tensor key,Tensor value);
    KvView view();
    void release();
}
```

简单实现预分配最大长度；更复杂实现按页增长，避免每步 concat 分配新数组以及复制所有旧 KV。每条请求拥有自己的逻辑位置和缓存所有权，释放时不能误删其他请求引用的共享前缀。

## 37.8 验证缓存没有改变模型

```java
TokenLogits full = model.predictLogits(prefix.append(next));
DecodeResult cached = model.decode(next,model.prefill(prefix).cache());
assertClose(full.scores(),cached.logits().scores(),tolerance);
```

覆盖多个 decode step、不同 prompt 长度、GQA、padding、RoPE offset 与上下文边界。测试结果以 logits 误差和分布一致性为主，随机采样结果不同不一定证明计算错了。

下一章：既然 Prefill 和 Decode 的计算性质不同，服务端应该怎样调度它们？

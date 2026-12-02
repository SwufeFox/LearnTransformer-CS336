---
title: '已经算过的历史，为什么还要再算？'
subtitle: 'KV Cache 与增量自回归推理'
description: '从因果注意力的不变性出发，推导为什么要缓存历史的 Key 与 Value，并理清增量位置、显存预算与生命周期管理的工程坑点。'
---

回头看第 1 章的自回归生成循环：每生成一个新 Token，我们都要把整段 `context` 原封不动再送进 `model.predict(context)` 从头算一遍。

如果生成一篇 4000 字的文章，第 1 个 Token 就被重复算了 4000 次。这显然极其浪费。

之所以能省掉这笔重复计算，靠的是因果注意力（Causal Attention）的一条关键不变性：**在序列末尾追加未来 Token，不会改变前面已经算好的过去 `HiddenStates`**。

## 37.1 从因果约束推导缓存

只要模型处于确定性的 inference 模式（权重固定、关闭随机 Dropout），并且我们没有截断历史或改写前面的位置编号，那么位置 `i` 的隐藏表示就严格只依赖 `0 … i` 这些前缀位置。

因此，当我们在序列后面追加新 Token 时，过去位置的 Key 和 Value 完全保持不变：

```java
TokenSequence prefix = tokenize("我 喜欢");
TokenSequence extended = prefix.append(tokenId("狐狸"));
```

对于 `prefix` 中任意一个已经存在的位置，原始前向和扩展前向在每一层算出来的 `K`、`V` 在数学上是完全相同的（实际硬件上可能因为浮点 kernel 选择不同而有微小舍入误差）。

当然，这条性质也有明确边界：它不适用于能双向看到未来 Token 的 Encoder，也不适用于训练过程中每一步都在更新参数的模型。

## 37.2 缓存属于每一层

明确了可以复用历史之后，先用强类型把缓存结构定义清楚：

```java title="cs336/LayerKvCache.java"
public record LayerKvCache(Tensor keys, Tensor values, int length) {
    // 逻辑形状 [B, Hkv, T, headDim]
}

public record ModelKvCache(List<LayerKvCache> layers, int nextPosition) {
}

public record DecodeResult(TokenLogits logits, ModelKvCache cache) {
}
```

这里要避开一个常见的概念误区：KV Cache **不是**一张保存模型最终输出的大表，而是**每一层 Attention 各自持有的一份 `K` 和 `V` 缓存**。因为第 `l + 1` 层的 `K`、`V` 是由第 `l` 层的输出投影出来的，层与层之间绝不能共用同一份历史缓存。

另外，`ModelKvCache` 里专门带上了 `nextPosition`，用来追踪当前已经写到了序列的第几位——后面做 RoPE 位置编码全靠它对齐。

## 37.3 Prefill 一次，Decode 多次

在接口层面上，增量推理天然分成两个阶段：

```java title="cs336/IncrementalModel.java"
interface IncrementalModel {

    DecodeResult prefill(TokenSequence prompt);

    DecodeResult decode(TokenId newToken, ModelKvCache past);
}
```

这两个方法分工非常明确：

- **`prefill(prompt)`**：一次性并行处理完用户输入的整段 `prompt`，把每一层对应的 `K`、`V` 写入缓存，并返回最后一个位置预测出的 `logits`。
- **`decode(newToken, past)`**：在接下来的每一步，只把刚刚采样出来的新 Token 送进模型，复用 `past` 里的历史缓存，追加这一个新位置的 `K`、`V`，再吐出下一个位置的 `logits`。

把它们串成完整的生成循环：

```java
DecodeResult state = model.prefill(prompt);

for (int i = 0; i < maxNewTokens; i++) {
    TokenId next = sampler.sample(state.logits());
    output.append(next);

    if (next.equals(eos) || i + 1 == maxNewTokens) {
        break;
    }

    state = model.decode(next, state.cache());
}
```

这段循环藏着一个推理引擎里极易踩中的 **off-by-one 陷阱**：

当 `sampler.sample(state.logits())` 刚抽样出 `next` 时，这个新 Token 还没有送进模型算过，它的 `K`、`V` 此时**不在** `state.cache()` 里。如果循环在最后一步直接 `break` 退出，那么最后拿到的 `state.cache()` 实际上比已生成的完整序列落后了一位；要是下一轮多轮对话想接着复用这份缓存，必须先把那个尚未解码的末尾 Token 补送进模型才行。

## 37.4 单层 Decode 做了什么？

钻进单层 Attention 的 `decode` 内部，一次增量前向其实只处理一个位置的向量：

```java
Tensor q = splitHeads(Wq.forward(newHidden));   // [B, Hq, 1, d]
Tensor k = splitKvHeads(Wk.forward(newHidden)); // [B, Hkv, 1, d]
Tensor v = splitKvHeads(Wv.forward(newHidden));

q = rope.apply(q, absolutePosition);
k = rope.apply(k, absolutePosition);

cache.append(k, v);
Tensor output = attention(q, cache.keys(), cache.values());
```

代码只有短短几行，但有三个细节最容易写错：

- **缓存的是旋转后的 `K`**：这里先对新算出的 `k` 执行了 `rope.apply(k, absolutePosition)`，再追加进 `cache`。因此下一轮读出来的旧 Key 已经带好了各自的位置旋转，**绝不能**再对缓存里的旧 `K` 重复施加 RoPE。
- **Query 长度是 1，Key 长度是历史加 1**：新位置的 `q` 排在最末尾，理应能读取缓存里所有历史位置以及它自己（除非存在 padding 或滑动窗口限制需要额外屏蔽）。
- **因果掩码的偏移量**：不能直接把一个没考虑 `pastLength` 偏移的方形下三角 causal mask 套在 `[1, past + 1]` 上——否则只取左上角第 0 行的掩码，新 Query 就会被误屏蔽掉几乎所有历史 Key。

## 37.5 计算量到底省了多少？

暂时忽略隐藏维度的常数因子，假设从长度 `0` 开始自回归生成 `T` 个 Token，对比一下开不开缓存的计算量：

- **不带缓存**：第 `t` 步重算整段 Attention 需要约 `O(t²)`，累计 `O(T³)`；线性层每步处理 `t` 个 Token，累计 `O(T²)`。
- **开启 KV Cache**：第 `t` 步只需用 `1` 个新 Query 去匹配 `t` 个历史 Key，Attention 累计降到 `O(T²)`；线性层每步只处理 `1` 个 Token，累计更是从 `O(T²)` 降到 `O(T)`。

```data title="假设生成 4 个 Token 的匹配位置数（因果有效项）"
历史长度 t | 整段重新计算 | 新 Query 增量
1 | 1 | 1
2 | 3 | 2
3 | 6 | 3
4 | 10 | 4
```

不过工程上必须保持清醒：真实系统还有 `prompt` 长度、Batch 大小和 GPU kernel 并行度，不能简单把理论渐近阶数之比当成实际的端到端加速倍数。而且随着上下文越来越长，每生成一个新 Token 依然要把越来越庞大的历史 `K`、`V` 从显存里全部读出来一次。

## 37.6 缓存显存公式

KV Cache 省下了计算，代价则是把计算换成了实打实的显存占用。我们可以直接写出它的精确字节公式：

```java
long cacheBytes(
        int layers,
        int batch,
        int positions,
        int kvHeads,
        int headDim,
        DType dtype) {
    return 2L * layers * batch * positions * kvHeads * headDim * dtype.bytes;
}
```

代一组现代模型的典型数字感受一下：假设 `32` 层、`8` 个 KV Head（GQA）、`128` 维 `headDim`、使用 `BF16`（2 字节）：

- 每条序列每多 `1` 个 Token，就要吃掉 `131,072` 字节（刚好 `128 KiB`）。
- 跑到 `4096` 个 Token 时，单条请求的 KV Cache 就占了 `512 MiB`。
- 同时并发服务 `16` 条这么长的请求，光 KV Cache 就要 `8 GiB` 显存。

模型权重和 KV Cache 是两本完全不同的账：权重占用在服务启动时就固定了，而 KV Cache 会随着并发 `batch` 和序列长度 `positions` 线性膨胀。

## 37.7 不要每次 append 都复制历史

明白了 KV Cache 动辄数 GB 的体积后，存储接口的设计就不能太天真：

```java title="cs336/KvStorage.java"
public interface KvStorage {

    int length();

    int capacity();

    void append(Tensor key, Tensor value);

    KvView view();

    void release();
}
```

如果每次 `append` 都像拼接普通不可变数组那样做一次 `concat`，每步都要分配新内存并把前面几千个 Token 的 `K`、`V` 完整复制一遍，带宽开销会立刻爆炸。

简单的做法是按最大序列长度预先分配好一整块缓冲区；更成熟的推理系统则会按固定大小的页（Page）动态申请与拼接，既避免每次复制历史，又不至于为短请求白白预占几千个 Token 的空位。同时还要管好缓存所有权：每条请求拥有自己独立的逻辑长度与生命周期，当多条请求共享同一段系统提示词前缀时，`release()` 必须基于引用计数安全释放，绝不能误删其他请求还在读取的共享前缀。

## 37.8 验证缓存没有改变模型

加上缓存机制后，最核心的正确性测试就是验证「带缓存增量解码」和「整段从头前向」在数值上完全一致：

```java
TokenLogits full = model.predictLogits(prefix.append(next));
DecodeResult cached = model.decode(next, model.prefill(prefix).cache());
assertClose(full.scores(), cached.logits().scores(), tolerance);
```

写测试时，应当覆盖连续多步 `decode`、不同长度的 `prompt`、GQA 分组、padding 掩码、RoPE 位置偏移以及上下文长度上限边界。检验标准应以 `logits` 数值误差和概率分布一致性为准——如果因为随机采样导致两次吐出的文本不一样，那不代表缓存实现有错。

下一章：既然我们已经看到，一次性处理整段提示词的 `Prefill` 和每次只算一个 Token 的 `Decode` 负载特性截然不同，那么推理服务端在面对大量并发请求时，应该怎样把它们调度到一起？

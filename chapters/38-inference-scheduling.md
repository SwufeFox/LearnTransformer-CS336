---
title: '生成第一个 Token 与生成下一个 Token 是两类负载'
subtitle: 'Prefill、Decode、Continuous Batching 与 Paged KV'
description: '区分 TTFT 与 TPOT，推导权重复用、批处理、分页缓存及服务端调度策略。'
---

上一章定义了增量推理接口。现在要从单个请求扩展为同时服务多个请求的推理系统。

## 38.1 为延迟定义类型

```java title="cs336/InferenceMetrics.java"
public record InferenceMetrics(double timeToFirstTokenMs,
    double meanTimePerOutputTokenMs,double endToEndMs,
    long promptTokens,long generatedTokens) {}
```

TTFT 是收到请求到第一个输出 Token 的时间，通常包括排队、tokenize、prefill 和首次采样。TPOT 常指第一个输出 Token 之后的平均每 Token 间隔；若只有一个输出 Token，该值没有定义。服务吞吐与单请求延迟要分别报告，不能用一个 tokens/s 代替所有指标。

## 38.2 为什么 Prefill 偏计算，Decode 偏带宽？

Prefill 一次处理整个 prompt，权重可以同时被许多 Token 复用。Decode 每条请求每次只处理一个 Token，对于低 batch 通常接近矩阵向量乘法，读取权重的开销很大。

假设 1B 参数、BF16，单卡 HBM 带宽 500 GB/s。如果每个 decode step 都至少读取 2 GB 权重，那么仅读取权重的理想时间下界为 4 ms。忽略所有其他成本，约 250 steps/s；不是实测性能。

```java
record DecodeBandwidthEstimate(long weightBytes,double bandwidth) {
    double minimumSeconds() { return weightBytes/bandwidth; }
}
```

若一次处理 16 条请求的各一个 Token，权重仍有复用机会，系统吞吐可能明显增加。不过还需读取每条请求的历史 KV；长上下文时，KV 流量也可能成为瓶颈。

## 38.3 静态 Batch 为什么浪费计算？

请求 A 生成 10 Token，B 生成 100 Token。如果静态 batch 必须等 B 完成才接收新请求，那么 A 的槽位会闲置 90 步。

```java title="cs336/ActiveRequest.java"
record RequestId(long value) {}
record ActiveRequest(RequestId id, ModelKvCache cache,
    TokenId pendingToken, int generated, int maxNewTokens) {}
```

Continuous Batching 允许每个 decode step 根据活跃请求集合重新组成 Batch，已完成请求立即释放槽位，新请求可以进入。

```mermaid title="动态 Batch 的生命周期"
flowchart LR
  A["请求队列"] --> B["Admission / Prefill"]
  B --> C["活跃 Decode Batch"]
  C --> D["采样 / 流式返回"]
  D -->|未完成| C
  D -->|完成或取消| E["释放 KV"]
```

## 38.4 变长缓存需要寻址系统

预分配每条请求最大上下文长度简单，但可能严重浪费显存。Paged KV 将物理存储分成固定 Token 容量的块，以逻辑 block table 映射不同请求的历史。

```java title="cs336/BlockTable.java"
record PageId(int value) {}
public record BlockTable(List<PageId> pages,int blockSize,int tokenCount) {
    PageId pageOf(int position) {
        if (position<0 || position>=tokenCount) throw new IndexOutOfBoundsException();
        return pages.get(position/blockSize);
    }
    int offsetOf(int position) { return position%blockSize; }
}
```

假设每页 16 Token，一条 33 Token 的请求需要 3 页，最后一页只用 1 个槽。分页避免为最大上下文预留全部存储，但存在末页内部碎片、页表和非连续访存开销。真正的 PagedAttention kernel 能按 block table 直接读取 KV，不必每步复制成连续大张量。

## 38.5 前缀共享与 Copy-on-Write

多条请求使用相同 system prompt 时，可以复用完全相同的前缀 KV。

```java
record PrefixKey(String modelVersion,String tokenizerVersion,
                 String adapterVersion,List<TokenId> exactTokens) {}
```

位置、mask、模型参数、adapter 及输入 token 均要一致。不能仅使用原始文本相同作为充分条件。共享页需要引用计数；如果两条请求在同一未填满页后继续写入不同 Token，要进行 copy-on-write，不能互相污染历史。

## 38.6 Admission Control

```java
record SchedulerBudget(int maxBatchTokens,int maxLiveRequests,
                       long freeKvBytes) {}
```

每次调度应考虑本轮计算 Token 数、活跃请求 KV 占用、未来可能增长的缓存以及公平性。请求过多时需要排队、预留空间、暂停或采用明确的抢占策略，而不是无限创建 cache 直至 OOM。

Prefill 很长时可能阻塞已有 decode。Chunked Prefill 将长 prompt 切段，穿插 decode，改善流式响应的尾部延迟；代价是长 prompt TTFT 可能变化。数学上每段须保留先前 KV 和正确的绝对位置。

## 38.7 采样也是一份契约

```java
record SamplingConfig(double temperature,int topK,double topP,long seed) {}
```

Temperature 通过 logits/T 调节分布；T=0 时定义 greedy，而不是实际除零。Top-k 只保留最高 k 个分数；top-p 在排序后保留累计概率达到阈值的最小集合，再归一化采样。具体顺序要记录，不同过滤顺序可能改变结果。每请求 RNG 独立才能避免动态 batch 改变采样序列。

## 38.8 如何评价服务？

固定模型、dtype、硬件和请求长度分布，改变并发数，记录 TTFT p50/p95、TPOT p50/p95、端到端延迟、每秒生成 Token、请求成功率与峰值显存。吞吐提升但 p95 超出服务目标，并不能称为无条件优化。

参考 [PagedAttention/vLLM](https://arxiv.org/abs/2309.06180)。下一章：如果 Decode 主要读取权重，能不能少读一些字节？

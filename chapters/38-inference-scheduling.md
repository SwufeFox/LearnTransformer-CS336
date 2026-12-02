---
title: '生成第一个 Token 与生成下一个 Token 是两类负载'
subtitle: 'Prefill、Decode、Continuous Batching 与 Paged KV'
description: '从单请求接口走向多请求服务：区分 TTFT 与 TPOT，推导权重复用、动态批处理、分页缓存与服务端调度边界。'
---

上一章我们用 `IncrementalModel` 把单条请求的推理拆成了 `prefill` 和 `decode` 两步。

但真正在服务端跑起来时，系统面对的不是「一条请求从头跑到尾」，而是几十甚至上百条长度各异、到达时间随机的请求同时涌入。今天我们要把单个请求的增量接口，扩展成一套能稳定服务多请求的推理调度系统。

## 38.1 为延迟定义类型

评价推理系统时，只报一个「每秒生成多少 Token」往往会掩盖用户体验的真实问题——交互式对话看重首字有多快弹出，长文本输出看重后续吐字是否流畅，系统运维则关心总吞吐和资源利用率。

先把这些关键指标固定进类型里：

```java title="cs336/InferenceMetrics.java"
public record InferenceMetrics(
        double timeToFirstTokenMs,
        double meanTimePerOutputTokenMs,
        double endToEndMs,
        long promptTokens,
        long generatedTokens) {
}
```

这里有三个必须分开看清的口径：

- `timeToFirstTokenMs`（TTFT）：从收到请求到吐出第一个输出 Token 的时间，通常涵盖排队、tokenize、整段 `prefill` 以及首次采样。
- `meanTimePerOutputTokenMs`（TPOT）：第一个输出 Token 之后，平均每生成一个新 Token 的时间间隔。注意一个边界情况：如果 `generatedTokens == 1`，没有「后续 Token」，TPOT 在数学上是没有定义的。
- 系统吞吐与单请求延迟必须分开报告。高并发下把 Batch 拉大，总 `tokens/s` 可能很好看，但单条请求的 TTFT 和 TPOT 却可能已经劣化到不可用——绝不能用一个全局吞吐数字代替全部服务指标。

## 38.2 为什么 Prefill 偏计算，Decode 偏带宽？

把 `prefill` 和 `decode` 放回第 25 章的 Roofline 模型里看，两者的硬件瓶颈几乎完全相反：

- **Prefill 偏计算（Compute-bound）**：一次把整段 prompt 送进模型，同一份权重矩阵会被 prompt 里的成百上千个 Token 同时复用，算术强度高，更容易吃满 GPU 的矩阵算力。
- **Decode 偏带宽（Memory-bound）**：每条请求每步只推进 1 个新 Token。当并发 Batch 较小时，线性层几乎退化成「矩阵 × 向量」乘法——算不了几下，却要把整层权重老老实实从 HBM 读一遍。

拿一个具体量级来感受这笔带宽账：假设模型有 1B 参数、使用 BF16（每个参数 2 字节），运行在单卡 HBM 带宽为 500 GB/s 的设备上。

每个 decode step 至少要把 2 GB 权重读进计算单元，光读取权重这一项的理想时间下界就是：

```java
record DecodeBandwidthEstimate(long weightBytes, double bandwidth) {

    double minimumSeconds() {
        return weightBytes / bandwidth;
    }
}
```

把 `2 GB / 500 GB/s` 代入，下界大约是 `4 ms`——即便完全忽略其他所有开销，单步频率上限也只有约 `250 steps/s`。请注意，这只是理想带宽下界，不是实测性能。

反过来想，如果一次同时处理 16 条请求的各 1 个新 Token，大家共用同一遍权重读取，权重就能被 16 个 Token 摊薄，系统总吞吐会明显抬升。但这里还有第二笔带宽账：Attention 阶段必须读取每条请求各自的历史 KV Cache。上下文一旦拉长，KV 流量本身就会反客为主，成为新的带宽瓶颈。

## 38.3 静态 Batch 为什么浪费计算？

既然并发 Batch 能摊薄权重读取，那把几条请求打包成一个静态 Batch 一起跑行不行？

举个最直观的例子：请求 A 只生成 10 个 Token 就结束了，同批的请求 B 却要生成 100 个 Token。如果静态 Batch 必须等整批里最慢的 B 跑完才能腾出空位接收新请求，那么请求 A 占用的槽位和缓存就会白白闲置整整 90 步。

为了打破这种绑架，调度器需要以「单步、单请求」为粒度跟踪状态：

```java title="cs336/ActiveRequest.java"
record RequestId(long value) {
}

record ActiveRequest(
        RequestId id,
        ModelKvCache cache,
        TokenId pendingToken,
        int generated,
        int maxNewTokens) {
}
```

在这套抽象下，**Continuous Batching（连续批处理）** 的思路就水到渠成了：不再把整条生命周期绑死在同一个 Batch 里，而是在**每一个 decode step** 开始前，重新清点当前活跃的 `ActiveRequest` 集合。

已经输出 EOS 或达到 `maxNewTokens` 的请求当场退出、立刻释放槽位；队列里等待的新请求不必干等整批结束，马上就能补位进来。

```mermaid title="动态 Batch 的生命周期"
flowchart LR
  A["请求队列"] --> B["Admission / Prefill"]
  B --> C["活跃 Decode Batch"]
  C --> D["采样 / 流式返回"]
  D -->|未完成| C
  D -->|完成或取消| E["释放 KV"]
```

## 38.4 变长缓存需要寻址系统

动态进出解决了计算槽位的浪费，但显存里还有一个更棘手的问题：每条请求最终要生成多长，在进来之前往往并不知道。

如果按模型支持的 `maxContextLength` 为每条请求一次性预分配连续显存，大部分时候都会留下大块无人使用的「虚空缓存」。既然操作系统早就用虚拟内存分页解决了进程地址碎片问题，推理系统也可以如法炮制——这就是 **Paged KV**。

它把物理 KV 显存切分成固定 Token 容量的页（Block），每条请求只按需申请页面，并用一张逻辑 `BlockTable` 记录逻辑位置到物理页的映射：

```java title="cs336/BlockTable.java"
record PageId(int value) {
}

public record BlockTable(List<PageId> pages, int blockSize, int tokenCount) {

    PageId pageOf(int position) {
        if (position < 0 || position >= tokenCount) {
            throw new IndexOutOfBoundsException();
        }
        return pages.get(position / blockSize);
    }

    int offsetOf(int position) {
        return position % blockSize;
    }
}
```

写这段索引映射时最容易踩的坑是越界：`tokenCount` 是当前实际已写入的 Token 数，哪怕物理页上还有空余槽位，超过 `tokenCount` 的 `position` 依然是非法读取。

算一笔简单的账：假设 `blockSize = 16`，一条 33 个 Token 的请求需要 3 页，其中第 3 页只用了 1 个槽位，剩下 15 个槽位就是末页内部碎片。分页省掉了为最大上下文预留全部空间的巨大浪费，但它也引入了末页碎片、页表管理以及非连续访存的开销。

因此，真正的 PagedAttention kernel 必须能够顺着 `BlockTable` 直接跳跃读取各页中的 KV，而不能在每一步先把碎片页重新拷贝拼接成连续大张量——否则带宽账单会瞬间被打回原形。

## 38.5 前缀共享与 Copy-on-Write

在真实服务里，大量请求往往带着一模一样的系统提示词（System Prompt）或共享文档前缀。既然第 37 章证明了因果 Attention 下过去位置的 KV 只依赖前缀本身，多个请求能不能直接共享同一批前缀页面？

可以，但共享缓存的键必须写得极其严格：

```java
record PrefixKey(
        String modelVersion,
        String tokenizerVersion,
        String adapterVersion,
        List<TokenId> exactTokens) {
}
```

这里有一个工程上常犯的错：只拿「原始字符串相等」作为复用凭证。事实上，只要下面任何一项对不上，算出来的 KV 就不再等价：

- 模型权重版本、LoRA/Adapter 版本或 Tokenizer 版本不同；
- 位置编码起始偏移或 Attention Mask 规则不同；
- 切分后的精确 `TokenId` 序列有任何细微差异（哪怕只是多了一个前导空格导致的分词变化）。

即使安全命中了共享页，写入新 Token 时还得配合**引用计数**与 **Copy-on-Write（写时复制）**：如果某条共享前缀的最后一页还没填满，当两条请求各自往后追加不同 Token 时，绝不能直接往原页面覆盖写入，必须先复制出独立页面再修改，避免把彼此的对话历史互相污染。

## 38.6 Admission Control

显存和算力永远是有限的。如果不管不顾地放行所有新请求，即使开了 Continuous Batching 和 Paged KV，系统还是会在并发高峰期一起 OOM。

调度器在每轮做准入控制（Admission Control）时，至少要盯着下面几项预算：

```java
record SchedulerBudget(
        int maxBatchTokens,
        int maxLiveRequests,
        long freeKvBytes) {
}
```

- **本轮计算量**：所有参与当前步的 Token 总数不能超过 `maxBatchTokens`。
- **现有与未来增量缓存**：不仅要看当前已占用的 KV，还要给活跃请求接下来继续生长留出空间。
- **公平性与过载处理**：当预算吃紧时，系统应该明确地让新请求排队、预留页额度，或者按策略暂停/抢占（Preemption）低优先级请求，而不是无限创建缓存直到进程崩溃。

另一个影响尾部延迟的常见冲突来自长 prompt。一条 8K Token 的 `prefill` 跑下去，可能把正在流式吐字的十几条 `decode` 请求整整卡住几百毫秒。

**Chunked Prefill（分块预填充）** 把长 prompt 切成若干小块，在块与块之间穿插执行活跃请求的 `decode` 步。这样能显著改善流式响应的尾部延迟，代价是长 prompt 自身的 TTFT 可能会拉长或产生波动。从数学上讲，分块时每一段都必须正确承接前面分块留下的 KV，并传入严格连续的绝对位置编号。

## 38.7 采样也是一份契约

拿到模型输出的 logits 之后，如何选出下一个 Token 同样属于推理系统的核心契约：

```java
record SamplingConfig(double temperature, int topK, double topP, long seed) {
}
```

这四个字段背后各有容易出错的细节：

- `temperature` 通过计算 `logits / T` 缩放分布的陡峭程度；当 `T = 0` 时，应该在语义上直接定义为 greedy（`argmax`），绝不能真的拿去作除数引发除零异常。
- `topK` 只保留得分最高的 `k` 个候选；`topP`（Nucleus Sampling）则先把候选按概率从高到低排序，保留累计概率刚好达到阈值 `p` 的最小集合，再重新归一化后采样。
- **过滤顺序必须写进契约**：先做 `topK` 再做 `topP`，和先做 `topP` 再做 `topK`，留下的候选集合与最终概率分布未必相同。
- **每条请求必须持有独立的 RNG**：如果全 Batch 共用同一个随机数生成器，Continuous Batching 里其他请求的加入或退出就会打乱当前请求的随机数消耗顺序，导致同一条请求在相同 `seed` 下无法复现输出。

## 38.8 如何评价服务？

评估一个推理服务，不能只挑最顺眼的那组参数晒一个峰值吞吐。严谨的服务基准测试应当这样做：

1. **固定基准条件**：锁定模型权重、精度（`dtype`）、硬件配置以及真实的请求输入/输出长度分布；
2. **扫描并发压力**：逐步提高并发请求数或到达速率；
3. **记录全维度指标**：同时汇报 TTFT 的 p50/p95、TPOT 的 p50/p95、端到端延迟、每秒生成 Token 数、请求成功率以及峰值显存。

如果某项改动把系统总吞吐提上去了，却让 TTFT 或 TPOT 的 p95 越过了服务目标（SLO），那它就不能算作无条件的优化——它只是换了一种延迟与吞吐的权衡点。

参考 [PagedAttention/vLLM](https://arxiv.org/abs/2309.06180)。

下一章：既然 Decode 阶段主要的时间花在从显存读取权重，那我们能不能想办法让每个权重少占几个字节？

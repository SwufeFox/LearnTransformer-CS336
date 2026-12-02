---
title: '没在计算的参数，不必一直留在每张卡'
subtitle: 'ZeRO、FSDP 与状态分片'
description: '从重复训练状态的字节预算推导 ZeRO 三阶段、参数按需收集与 FSDP 的通信权衡。'
---

第 20 章估算过混合精度 AdamW 的典型静态训练状态：平均每个参数要占 16 字节。

在普通数据并行（DP）里，每张 GPU 都各自拿着一份完全相同的训练状态——等于把这 `16N` 字节原封不动复制了 `p` 份。参数量上到十亿甚至百亿之后，这种冗余存储极其昂贵。

ZeRO（Zero Redundancy Optimizer）和 FSDP 的核心想法非常朴素：既然大多数参数和优化器状态在当前这一微秒根本没在参与计算，就不必一直留在每张卡上。

## 33.1 先给状态分类

先把单卡上所有的训练状态拆成强类型字段，方便后面逐项切分：

```java title="cs336/TrainingStateBytes.java"
public record TrainingStateBytes(
        long modelWeight,
        long gradient,
        long masterWeight,
        long firstMoment,
        long secondMoment) {

    long total() {
        return modelWeight + gradient + masterWeight + firstMoment + secondMoment;
    }
}
```

对于一个包含 `N` 个参数的模型，按第 20 章的经典混合精度布局拆开看：

- `modelWeight`（BF16 前向/反向权重）：`2N` 字节。
- `gradient`（BF16 梯度）：`2N` 字节。
- `masterWeight`（FP32 主权重）：`4N` 字节。
- `firstMoment` 与 `secondMoment`（FP32 的 Adam 一阶矩和二阶矩）：共 `8N` 字节。

把 FP32 主权重和两个动量矩合称为 Optimizer 状态（共 `12N` 字节），总计刚好是 `16N` 字节。需要说明，这只是一种教学用的典型内存布局，不代表所有训练框架都固定按这个字节数存储。

## 33.2 ZeRO Stage 1：只分片优化器

观察上面的账本，立刻能发现最大的一块肥肉：Optimizer 状态占了整整 `12N` 字节（四分之三），但它们在整个训练步里只在 `optimizer.update(...)` 那一刻出场，而且第 `i` 个参数的 AdamW 更新完全不依赖第 `j` 个参数。

于是 ZeRO Stage 1 选择先把优化器状态按 DP 路数 `p` 切分：每张卡依然持有完整的模型权重和梯度，但只保管属于自己的那 `1 / p` 份主权重和动量；更新完毕后，各卡再把更新后的 BF16 权重片段通过 `allGather` 拼回完整权重：

```java
Tensor fullGrad = allReduceSum(localGrad, dpGroup).divide(dpSize);
Tensor gradShard = fullGrad.shard(localRange);

optimizer.update(localMasterShard, gradShard, localMoments);

Tensor fullWeight = allGather(localMasterShard.cast(DType.BF16), dpGroup);
```

算一下每张卡的理想静态状态字节数：完整权重 `2N` + 完整梯度 `2N` + 分片后的优化器状态 `12N / p`，合计 `4N + 12N / p`。它省掉了最占地方的 Optimizer 状态，但完整梯度的 `2N` 占用还没有动。

## 33.3 Stage 2：连梯度也分片

再看上面 `Stage 1` 的代码，其实藏着一处浪费：`allReduceSum` 把完整梯度 `fullGrad` 发给了每一张卡，可紧接着下一行 `fullGrad.shard(localRange)` 就把属于别人那 `(p - 1) / p` 的梯度直接丢掉了。

既然每张卡最后只更新自己那份参数，那根本不需要每张卡都拿到完整梯度。把 `allReduceSum` 换成 `reduceScatterSum`——在求各卡梯度和的同时，直接把归约结果切好片，各自只收自己那一份：

```java
Tensor gradShard = reduceScatterSum(localGradient, dpGroup, 0)
        .divide(dpSize);
```

这样各 Rank 就不必在整个训练步里始终留着一份完整的归约梯度。工程上如果再配合梯度分桶（bucket），在反向传播过程中每算好一桶就立刻 `reduceScatter` 并释放本地桶缓存，峰值显存还能继续下降。

此时每卡的理想持久状态降到 `2N + 14N / p`（完整权重 `2N`，加上分片的梯度与优化器状态 `(2N + 12N) / p`）。不过要注意一个容易踩的坑：`reduceScatterSum` 在发起通信前，输入端依然需要一定大小的局部梯度缓冲区，不能单靠持久状态公式就以为绝对不会 OOM。

## 33.4 Stage 3 / Full Shard：参数也分片

既然梯度和优化器都切开了，最后剩下的 `2N` 模型权重也可以按 DP Rank 分片：

```java title="cs336/ShardedParameter.java"
public record ShardedParameter(
        Tensor localWeight,
        Shape globalShape,
        ShardSpec spec) {
}
```

默认状态下，每张卡只长期保管属于自己的那 `1 / p` 参数分片。只有当计算即将走进某一个层时，大家才临时通过 `AllGather` 把这一层的完整权重拼起来；算完这一层，立刻把拼出来的完整权重释放掉；等到反向传播再走到这一层时，按需再收集一遍，算出本地梯度后用 `ReduceScatter` 发回各自的持有者，最后在本地完成 AdamW 更新。

```mermaid title="一个完全分片的层"
flowchart TD
  A["本地参数 shard"] --> B["AllGather 当前层"]
  B --> C["Forward"] --> D["释放完整权重"]
  D --> E["Backward 前再次 gather"]
  E --> F["计算本地梯度"]
  F --> G["ReduceScatter 梯度"]
  G --> H["本地 AdamW 更新"] --> A
```

在强类型 Java 里，可以用 `try-with-resources` 和一个 `FullParameterLease` 来表达「完整权重只是临时借用」的生命周期契约：

```java
FullParameterLease lease = parameter.allGather(dpGroup);

try (lease) {
    HiddenStates output = layer.forward(input, lease.tensor());
    saveNecessaryActivations(output);
}
```

这里的 `lease` 刻意强调了内存释放的边界：**绝对不能在 Autograd 计算图还引用着完整权重张量时就把它提前释放**。真实的 FSDP 框架会通过专门的执行钩子（hook）、张量视图（view）以及反向传播时的按需重建机制来确保安全。另外，PyTorch FSDP 的 `FULL_SHARD` 策略与 ZeRO-3 核心思想一脉相承，但在参数展平（flatten）、重新分片（reshard）时机和通信调度细节上并不完全相同。

## 33.5 分片后的持久状态预算

以一个 `N = 1B`（十亿参数）的模型、`p = 4` 张卡为例（按十进制 GB 估算，沿用本节前面的布局假设），四个阶段的每卡持久训练状态对比如下：

```data title="每 Rank 理想持久训练状态" bars="GB"
策略 | GB
普通 DP | 16
ZeRO-1 | 7
ZeRO-2 | 5.5
ZeRO-3 | 4
```

看到 ZeRO-3 从 16 GB 降到 4 GB，很容易误以为每张卡总共只要 4 GB 显存就够了。但 `16N / p` 只是**持久训练状态**的下界，远不是全部显存需求，实际跑起来还要加上：

- 当前正在计算的完整层权重，以及预取中的下一层权重。
- 前向保留下来的 Activation（ZeRO 分片的是参数相关状态，不直接切分激活）。
- 临时通信缓冲区、CUDA allocator 的碎片与框架运行时开销。

还要注意一条硬限制：如果模型里**单个最大层**的完整参数本身就已经超过单卡剩余显存，ZeRO-3 在算这一层时也必须把它完整 `AllGather` 出来——这时单靠 DP 维度分片已经救不了了，必须结合 Tensor Parallelism 或切分出更细的分片单位。

## 33.6 Prefetch 与重计算之间的权衡

如果每次走到当前层才发 `AllGather`，GPU 就会干等网络通信。为了把通信延迟藏在计算背后，实际系统通常会异步预取下一层的权重：

```java
CompletableFuture<FullParameterLease> next = gatherAsync(nextLayer);

compute(currentLayer);
currentLayer.release();

FullParameterLease ready = next.join();
```

预取虽然让通信与计算重叠、提高了吞吐，但代价是在交接窗口内同时有两层完整权重驻留在显存里，推高了峰值显存。

另一个常见的组合摩擦发生在 Activation Checkpointing（第 23 章）上：重计算会在反向传播时重跑一遍某段前向，如果前向算完已经把权重分片释放（reshard）了，那么每次重算都会再次触发一轮参数 `AllGather`，通信量随之上升。因此，模型分片、激活重计算与梯度累积这三件事必须放在同一个调度视角下联合权衡。

## 33.7 CPU Offloading 与 checkpoint

如果 GPU 显存还是不够，还可以把不常动用的 Optimizer 状态卸载（Offload）到主机的 CPU 内存中，等到参数更新时再搬运或直接在 CPU 上完成更新。但一定要分清「装得下」和「跑得快」：PCIe 总线带宽远低于 GPU 片上显存带宽，切勿把理论可容纳的模型规模直接当成实际训练速度。

此外，分片训练给保存和恢复 Checkpoint 也带来了新约束：

```java
record DistributedCheckpoint(
        long step,
        ModelConfig config,
        List<ShardManifest> parameterShards,
        List<ShardManifest> optimizerShards,
        DataCursor cursor,
        RngState rng) {
}
```

恢复训练时，不仅要保存各卡的分片清单（`ShardManifest`）、优化器分片，还必须把全局步数 `step`、数据读取游标 `cursor` 和随机数状态 `rng` 一起记下来。尤其容易踩的坑是：如果恢复训练时更换了总卡数（`worldSize`），必须先对分片做重分片（reshard）再加载，绝不能想当然地按原 `rank` 编号直接读取旧分片。

## 33.8 选择并行策略的顺序

面对显存不足或吞吐不够时，可以把不同瓶颈对应的优先排查方向整理成一张诊断表：

| 问题 | 优先考虑 |
| --- | --- |
| Activation 太大 | 减 micro batch、checkpoint、FlashAttention |
| 优化器状态装不下 | ZeRO-1/2、FSDP、offload |
| 最大权重层装不下 | TP、更细分片 |
| 层很多且互联较慢 | PP 或组合策略 |
| 模型能放下，需增吞吐 | DP |

需要强调，这些只是工程排障的大方向，不是死板的教条。动手改造并行拓扑之前，先测量单步耗时和真实的显存峰值分布，再决定如何组合。相关原始设计可进一步参考 [ZeRO](https://arxiv.org/abs/1910.02054) 与 [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html)。

下一卷：既然分布式系统已经能把模型稳稳地训练起来了，在真正按下启动键之前，我们先退一步问一个更根本的问题——在给定的总算力 FLOPs 预算下，究竟应该把模型做多大？

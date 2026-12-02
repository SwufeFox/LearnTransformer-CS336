---
title: '没在计算的参数，不必一直留在每张卡'
subtitle: 'ZeRO、FSDP 与状态分片'
description: '从重复训练状态的字节预算推导 ZeRO 三阶段、参数按需收集和 FSDP 的通信权衡。'
---

第 20 章估计了混合精度 AdamW 的典型训练状态：每个参数约 16 字节。DP 的每张卡重复持有全部状态，这在大模型上极不经济。

## 33.1 先给状态分类

```java title="cs336/TrainingStateBytes.java"
public record TrainingStateBytes(long modelWeight,
    long gradient, long masterWeight, long firstMoment, long secondMoment) {
    long total() {
        return modelWeight+gradient+masterWeight+firstMoment+secondMoment;
    }
}
```

假设 N 个参数，每参数 BF16 权重 2 B、BF16 梯度 2 B、FP32 主权重 4 B、两个 FP32 moment 共 8 B。将主权重归入 Optimizer 状态，则总共 16N 字节。这是示例布局，不代表所有框架都固定这样存储。

## 33.2 ZeRO Stage 1：只分片优化器

每张卡仍有完整模型和梯度，但各自只负责更新一部分参数对应的 Adam 状态。更新之后收集各卡更新后的参数片段，恢复完整低精度权重。

```java
Tensor fullGrad = allReduceSum(localGrad, dpGroup).divide(dpSize);
Tensor gradShard = fullGrad.shard(localRange);
optimizer.update(localMasterShard, gradShard, localMoments);
Tensor fullWeight = allGather(localMasterShard.cast(DType.BF16), dpGroup);
```

理想每卡状态字节为 4N + 12N/p。节省的是最昂贵的 optimizer states，并未减少完整梯度占用。

## 33.3 Stage 2：连梯度也分片

ReduceScatter 将所有 Rank 的梯度相加，并把归约后结果的不同片段返回给各 Rank。

```java
Tensor gradShard = reduceScatterSum(localGradient, dpGroup, 0)
    .divide(dpSize);
```

各 Rank 不必在整个训练步骤中都保留归约后的完整梯度。若在 backward 的 bucket 就绪时 reduce-scatter 并释放，峰值会进一步下降。理想持久状态为 2N + 14N/p。

注意 ReduceScatter 的输入仍需一定的局部梯度缓冲区，不能只用持久状态公式保证不会 OOM。

## 33.4 Stage 3 / Full Shard：参数也分片

```java title="cs336/ShardedParameter.java"
public record ShardedParameter(Tensor localWeight,
    Shape globalShape, ShardSpec spec) {}
```

默认状态下，每张卡只保存一份参数分片。需要执行某一层时，将该层的权重 AllGather 到各卡；计算完成后释放完整权重。在 backward 中按需再次收集。

```mermaid title="一个完全分片的层"
flowchart TD
  A["本地参数 shard"] --> B["AllGather 当前层"]
  B --> C["Forward"] --> D["释放完整权重"]
  D --> E["Backward 前再次 gather"]
  E --> F["计算本地梯度"]
  F --> G["ReduceScatter 梯度"]
  G --> H["本地 AdamW 更新"] --> A
```

```java
FullParameterLease lease = parameter.allGather(dpGroup);
try (lease) {
    HiddenStates output = layer.forward(input, lease.tensor());
    saveNecessaryActivations(output);
}
```

Lease 用来强调完整参数的生命周期。不能在 Autograd 仍然引用完整权重的情况下释放内存；真实 FSDP 使用专门的 hook、view 与反向时重建机制。PyTorch FSDP 的 FULL_SHARD 等策略与 ZeRO-3 的核心思路相关，但具体 flatten、reshard 和通信调度不完全相同。

## 33.5 分片后的持久状态预算

N=1B，p=4；以下使用十进制 GB，假设上述布局：

```data title="每 Rank 理想持久训练状态" bars="GB"
策略 | GB
普通 DP | 16
ZeRO-1 | 7
ZeRO-2 | 5.5
ZeRO-3 | 4
```

这里 16N/p 不是 ZeRO-3 的完整显存需求。还要加当前 gathered layer、预取下一层、Activation、临时通信缓冲、CUDA allocator 和其他占用。若最大的单层完整参数本身装不下，还需 TP 或更细的分片单位。

## 33.6 Prefetch 与重计算之间的权衡

```java
CompletableFuture<FullParameterLease> next = gatherAsync(nextLayer);
compute(currentLayer);
currentLayer.release();
FullParameterLease ready = next.join();
```

预取让通信与计算重叠，但同时可能保留两层完整参数，增加峰值显存。重计算会重新执行部分 forward；如果每次 replay 都触发 gather，可能增加通信。模型分片、Activation Checkpointing 和梯度累积需要统一调度。

## 33.7 CPU Offloading 与 checkpoint

可以将 optimizer 状态放在 CPU 内存中，参数更新时进行设备与主机传输，甚至在 CPU 上更新。但 PCIe 带宽比片上内存低，不能把可容纳的模型大小直接当成训练速度。

```java
record DistributedCheckpoint(long step, ModelConfig config,
    List<ShardManifest> parameterShards,
    List<ShardManifest> optimizerShards,
    DataCursor cursor, RngState rng) {}
```

恢复时要保存分片元数据、optimizer、调度步数、数据位置和随机状态。更换 world size 需要重分片；不能直接假设 rank 编号相同就读取原分片。

## 33.8 选择并行策略的顺序

| 问题 | 优先考虑 |
| --- | --- |
| Activation 太大 | 减 micro batch、checkpoint、FlashAttention |
| 优化器状态装不下 | ZeRO-1/2、FSDP、offload |
| 最大权重层装不下 | TP、更细分片 |
| 层很多且互联较慢 | PP 或组合策略 |
| 模型能放下，需增吞吐 | DP |

这些是诊断方向，而不是硬性规则。先测每步耗时与实际峰值，再决定如何组合。参考 [ZeRO](https://arxiv.org/abs/1910.02054)、[PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html)。

下一卷：既然模型可以训练了，先问一件更重要的事——在固定 FLOPs 下，究竟应该训练多大的模型？

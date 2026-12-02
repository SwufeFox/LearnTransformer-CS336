---
title: '每张 GPU 看不同数据，但更新同一个模型'
subtitle: 'Data Parallelism 与梯度归约'
description: '推导数据并行的数学等价条件、AllReduce、梯度同步与通信开销。'
---

之前的梯度累积把大 Batch 沿时间拆开。数据并行（DP）则把它沿设备拆开。每个设备持有一份相同的模型副本，各自处理不同的样本，最后共同决定参数更新。

## 30.1 定义 Rank 与 Process Group

```java title="cs336/ParallelContext.java"
public record Rank(int value) {}
public record ProcessGroup(List<Rank> members) {
    public ProcessGroup { members = List.copyOf(members); }
    public int size() { return members.size(); }
}
public record ParallelContext(Rank rank, ProcessGroup group) {}
```

Rank 是参与通信的进程标识，不一定等于物理 GPU 编号。World size 是通信域中的进程数量。使用多个节点时，本地 GPU 编号可以重复，而全局 Rank 不能重复。

```java title="cs336/Collectives.java"
public interface Collectives {
    Tensor allReduceSum(Tensor local, ProcessGroup group);
    Tensor allGather(Tensor shard, ProcessGroup group, int axis);
    Tensor reduceScatterSum(Tensor full, ProcessGroup group, int axis);
    void broadcastInPlace(Tensor value, Rank root, ProcessGroup group);
}
```

collective 要求组内参与者以一致的顺序调用对应操作。否则一个进程在等梯度，另一个在等参数，系统可能永久阻塞。

## 30.2 为什么 DP 与大 Batch 等价？

设四张 GPU，每张计算两条等长训练序列。所有副本从同一参数 theta 开始。第 r 张 GPU 计算自己的平均梯度 g_r。

```java
Tensor globalGradient = allReduceSum(localGradient, group)
    .divide(group.size());
```

如果每个 local Batch 有相同的有效 Token 数，则这个平均梯度等于将全部样本合在一起的梯度。参数、优化器初始状态和更新规则一致时，各副本更新后的参数也一致（忽略舍入及随机性）。

```data title="四张 GPU 的单参数梯度"
Rank | 本地平均梯度
0 | -4
1 | -2
2 | 2
3 | -4
```

求和为 -8，平均为 -2。每张 GPU 最后都使用 -2，而不是各自更新。注意 AdamW 对梯度有非线性变换，先各自 AdamW 再平均权重并不等价于先平均梯度再 AdamW。

如果各卡有效 Token 数不同：

```java
long n = allReduceSum(localValidTokens, group);
Tensor sum = allReduceSum(localGradSum, group);
Tensor mean = sum.divide(n);
```

这里 localGradSum 是未除以本地 Token 数的梯度贡献。与第 22 章一致，先加总有效 Token，最后统一归一化。

## 30.3 AllReduce 到底做了什么？

```mermaid title="AllReduce Sum"
flowchart LR
  A["Rank 0: g0"] --> R["Sum"]
  B["Rank 1: g1"] --> R
  C["Rank 2: g2"] --> R
  D["Rank 3: g3"] --> R
  R --> E["每个 Rank 都收到相同的 sum"]
```

AllReduce 与把所有 Tensor 收集到 Rank 0 再广播的语义相同，但实现不必使用中央节点。Ring AllReduce 将张量切成 p 份，先 reduce-scatter，再 all-gather；每阶段 p-1 轮，每轮每个 Rank 发送一份分片。

```java
record RingCost(int ranks, long tensorBytes) {
    double bytesSentPerRank() {
        return 2.0 * (ranks - 1) / ranks * tensorBytes;
    }
}
```

这是理想 ring 中每 Rank 的发送字节（接收量相近），不是全网络流量。对于 4 张卡、1 GB 梯度，每卡发送约 1.5 GB。若有效单向链路带宽 25 GB/s，数据传输下界约 60 ms，尚未包含各轮延迟、拓扑和拥堵。

## 30.4 分布式训练步骤

```java title="cs336/DataParallelTrainer.java"
void step(TrainingBatch localBatch, ParallelContext ctx) {
    optimizer.zeroGrad();
    Loss localLossSum = model.lossSum(localBatch);
    localLossSum.backward();

    long tokens = collectives.allReduceSum(
        localBatch.validTokens(), ctx.group());
    if (tokens <= 0) throw new IllegalStateException();

    for (Parameter p : uniqueParameters(model)) {
        Tensor sum = collectives.allReduceSum(p.gradient(), ctx.group());
        p.gradient().copyFrom(sum.divide(tokens));
    }
    clipGradNorm(model.parameters(), 1.0);
    optimizer.step(scheduler.get(updateStep));
}
```

这段代码假定所有 Rank 拥有相同参数结构、梯度 dtype 与通信顺序，且 localLossSum 包括本卡所有有效 Token。实际实现将参数梯度合并为 bucket，避免每一个小 Tensor 都发起 collective。

## 30.5 通信可以与反向传播重叠

Backward 从后层开始，靠近输出端的梯度会先准备好。无需等待整张计算图的梯度都算完才同步。

```java
interface GradientBucket {
    boolean ready();
    AsyncCollective reduceAsync(ProcessGroup group);
}
```

当某个 bucket 的全部梯度 ready，便可以开始 AllReduce，同时计算更早层的梯度。Optimizer 必须等所有通信完成后才能更新。多个 Rank 必须采用一致的 bucket 顺序。

梯度累积时通常前几个 micro batch 暂停同步，仅最后一次同步累积后的梯度，减少通信次数。注意如果先按本地平均值缩放，再按全局平均值缩放，可能重复除以 world size。

## 30.6 DP 为什么无法解决所有 OOM？

| 对象 | 每张 GPU（普通 DP） |
| --- | --- |
| 模型参数 | 完整副本 |
| 梯度 | 完整副本 |
| AdamW 状态 | 完整副本 |
| Activation | 本地 Micro Batch |

DP 增加全局 batch 与训练吞吐，但每张 GPU 仍须容纳完整模型及优化器。如果模型训练状态本身就装不下，增加 DP 副本无效。

下一章：将一个 LinearLayer 的权重矩阵切开，让多个设备共同执行同一个 Token 的矩阵乘法。

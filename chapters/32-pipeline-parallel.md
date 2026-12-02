---
title: '不是每张 GPU 都必须执行每一层'
subtitle: 'Pipeline Parallelism 与流水线气泡'
description: '将模型层分为 Stage，以 Micro Batch 填充流水线，理解 GPipe、1F1B 和并行组合。'
---

Tensor Parallelism 需要在每层内部通信。如果将完整层按顺序放在不同设备，设备只需要交换层间 HiddenStates 与对应梯度。这就是 Pipeline Parallelism（PP）。

## 32.1 定义 Stage

```java title="cs336/PipelineStage.java"
public record StageId(int value) {}
public interface PipelineStage {
    StageId id();
    TracedForward forward(HiddenStates input);
    HiddenGradient backward(AutogradTape tape, HiddenGradient gradient);
}
```

24 层模型可以分为 4 个 Stage，每个 Stage 6 层。Stage 0 持有 Embedding，Stage 3 持有最终 Norm 和 LM Head。若输入输出权重共享跨 Stage，需要额外同步共享参数的梯度及更新，或者改用独立权重。

```mermaid title="前向从左到右，反向从右到左"
flowchart LR
  A["Stage 0: L0–5"] <--> B["Stage 1: L6–11"]
  B <--> C["Stage 2: L12–17"]
  C <--> D["Stage 3: L18–23"]
```

前向发送 HiddenStates，反向发送相同形状的 HiddenGradient。每个 Stage 只更新本地参数。

## 32.2 一条序列导致大量空闲

如果每个 Stage 前向耗时相同，只有一个 micro batch：Stage 0 完成后 Stage 1 才能开始，其他设备等待。四个 Stage 的每一步仅有一个在工作。

用多个 micro batch 填充流水线：

| 时间槽 | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- |
| 0 | F0 | — | — | — |
| 1 | F1 | F0 | — | — |
| 2 | F2 | F1 | F0 | — |
| 3 | F3 | F2 | F1 | F0 |
| 4 | — | F3 | F2 | F1 |
| 5 | — | — | F3 | F2 |
| 6 | — | — | — | F3 |

流水线填满后，每个时间槽四卡都在执行，但启动和收尾仍然空闲。这些空闲槽称为 bubble。

## 32.3 计算理想气泡比例

若 p 个 Stage、m 个 micro batch，各 Stage 的前向耗时相同，反向也按相同规律调度，GPipe 式全前向再全反向的理想效率为：

```java title="cs336/PipelineEfficiency.java"
public record PipelineEfficiency(int stages,int microBatches) {
    double utilization() {
        return (double)microBatches / (microBatches + stages - 1);
    }
    double bubbleFraction() { return 1.0-utilization(); }
}
```

```data title="4 个 Stage 的理想利用率" bars="利用率 %"
Micro Batches | 利用率 %
1 | 25
4 | 57.14
16 | 84.21
64 | 95.52
```

这个模型忽略通信、负载不均与调度差异。真实流水线耗时取决于最慢 Stage，而不是各 Stage 平均速度。

## 32.4 GPipe 的隐含显存问题

先完成所有 micro batch 的 forward，再按逆序 backward 时，早期 micro batch 的 Activation 需要长期保留。梯度累积虽然允许小 micro batch，却不能在 backward 之前释放其缓存。

```java
Map<MicroBatchId,AutogradTape> pending = new HashMap<>();
for (MicroBatch micro : incoming) {
    TracedForward f = stage.forward(micro.hidden());
    pending.put(micro.id(),f.tape());
    sendNext(micro.id(),f.output());
}
```

待反向梯度到达后才取出对应 tape。可结合第 23 章的 Checkpointing 减少保留的内部激活。

## 32.5 1F1B：一前一后交替

一种调度方式在 warmup 填满流水线后，让每个 Stage 交替进行一项 forward 和一项 backward，最后 drain 剩余反向。与全部 forward 再全部 backward 相比，它能缩短很多 Activation 的生命周期。

```java title="cs336/PipelineAction.java"
sealed interface PipelineAction permits ForwardAction, BackwardAction {}
record ForwardAction(int microBatchId) implements PipelineAction {}
record BackwardAction(int microBatchId) implements PipelineAction {}
```

```java
for (PipelineAction action : localSchedule) {
    switch (action) {
        case ForwardAction f -> forwardAndSend(f.microBatchId());
        case BackwardAction b -> backwardAndSend(b.microBatchId());
    }
}
```

真正的 scheduler 必须保证数据依赖与收发匹配，并通过异步通信避免环形等待。此处假设同步的全局 optimizer step，在所有 micro batch backward 完成之后更新参数。如果每个 micro batch 独立改变参数，则可能出现 forward 与 backward 读取不同版本权重的错误，需要另行设计权重版本和算法语义。

## 32.6 Stage 不要只按层数平分

Embedding 和 LM Head 可能很大，MoE 层耗时也不均匀。按实际 profile 切分，而不是只计算 `numLayers / stages`。

```java
record StageCost(long parameterBytes,double forwardMs,
                 double backwardMs,long peakActivationBytes) {}
```

需要同时满足每卡显存限制、Stage 耗时均衡、跨 Stage 激活流量可接受。一个 [2,2048,4096] BF16 激活为 32 MiB；每个 micro batch 跨边界发送一次前向激活和一次反向梯度（假设相同 dtype）。

## 32.7 3D Parallelism

```java title="cs336/ParallelConfig.java"
public record ParallelConfig(int dp, int tp, int pp) {
    long worldSize() { return (long)dp*tp*pp; }
}
```

例如 dp=2、tp=2、pp=4，需要 16 个 Rank。DP 组同步同一 Stage、同一 TP 分片的梯度；TP 组协作同一 Stage 的矩阵；PP 组沿层传递 Activation。全局有效 Batch 乘的是 dp，不是全部 Rank 数。

参考 [GPipe](https://arxiv.org/abs/1811.06965) 与 [Megatron 大规模训练](https://arxiv.org/abs/2104.04473)。

下一章：普通 DP 复制了 optimizer、梯度和参数。如果把这些状态也按 DP Rank 分片，会发生什么？

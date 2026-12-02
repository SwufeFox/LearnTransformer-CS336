---
title: '不是每张 GPU 都必须执行每一层'
subtitle: 'Pipeline Parallelism 与流水线气泡'
description: '把模型按层切分成 Stage，再用 Micro Batch 填满流水线——推导流水线气泡、GPipe 显存困局、1F1B 调度与 3D 并行组合。'
---

上一章的 Tensor Parallelism 把单个矩阵切开，代之以每层内部频繁的 `AllReduce` 通信。

如果换一种思路，不把每个矩阵拆碎，而是把完整的 Transformer 层按顺序分配给不同的 GPU，那么设备之间就只需要在层与层的交界处交换 `HiddenStates` 和对应的梯度。这就是 Pipeline Parallelism（PP，流水线并行）。

## 32.1 定义 Stage

在流水线并行里，连续的若干层被打包成一个 `PipelineStage`：

```java title="cs336/PipelineStage.java"
public record StageId(int value) {
}

public interface PipelineStage {

    StageId id();

    TracedForward forward(HiddenStates input);

    HiddenGradient backward(AutogradTape tape, HiddenGradient gradient);
}
```

以一个 24 层模型为例，可以均匀切分成 4 个 Stage，每个 Stage 负责 6 层：

- **Stage 0** 持有 Embedding 和第 0–5 层。
- **Stage 1、2** 分别持有第 6–11 层和第 12–17 层。
- **Stage 3** 持有第 18–23 层、最终的 Norm 以及 LM Head。

这里要注意一个权重共享的坑：如果输入 Embedding 和输出 LM Head 之间存在 Weight Tying，那么同一个参数就同时横跨了 Stage 0 和 Stage 3，反向传播时必须额外同步共享参数的梯度与更新，否则就干脆改用独立权重。

```mermaid title="前向从左到右，反向从右到左"
flowchart LR
  A["Stage 0: L0–5"] <--> B["Stage 1: L6–11"]
  B <--> C["Stage 2: L12–17"]
  C <--> D["Stage 3: L18–23"]
```

整条链路的数据流非常干净：前向时把 `HiddenStates` 往右传给下一个 Stage，反向时把形状完全相同的 `HiddenGradient` 往左传回上一个 Stage；每个 Stage 只负责更新自己本地持有的参数。

## 32.2 一条序列导致大量空闲

如果每个 Stage 的前向耗时相同，而我们一次只送入 1 个 micro batch，就会出现严重的算力浪费：Stage 0 算完之前，Stage 1 只能干等；Stage 1 算完之前，Stage 2 和 Stage 3 也在干等。四个 Stage 在任意时刻都只有一张卡在工作。

解决思路和工厂流水线完全一样——把一个大 Batch 拆成多个 micro batch 连续喂进去，让前一个 Stage 交接完 `F0` 就立刻开始算 `F1`：

| 时间槽 | Stage 0 | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- | --- |
| 0 | F0 | — | — | — |
| 1 | F1 | F0 | — | — |
| 2 | F2 | F1 | F0 | — |
| 3 | F3 | F2 | F1 | F0 |
| 4 | — | F3 | F2 | F1 |
| 5 | — | — | F3 | F2 |
| 6 | — | — | — | F3 |

流水线一旦填满（比如第 3 个时间槽），四张卡就能同时处于工作状态。不过在启动装填和末尾排空的阶段，依然避免不了空闲的空档——这些空白时间槽就叫做流水线气泡（Bubble）。

## 32.3 计算理想气泡比例

假设共有 `stages`（记为 `p`）个阶段、`microBatches`（记为 `m`）个微批次，且各 Stage 的前向耗时相同、反向也按对称规律调度。在 GPipe 式「先把所有 micro batch 前向跑完，再统一跑反向」的调度下，理想硬件利用率和气泡占比可以这样估算：

```java title="cs336/PipelineEfficiency.java"
public record PipelineEfficiency(int stages, int microBatches) {

    double utilization() {
        return (double) microBatches / (microBatches + stages - 1);
    }

    double bubbleFraction() {
        return 1.0 - utilization();
    }
}
```

把 `stages = 4` 代入，就能看到随着 `microBatches` 增多，气泡是如何被摊薄的：

```data title="4 个 Stage 的理想利用率" bars="利用率 %"
Micro Batches | 利用率 %
1 | 25
4 | 57.14
16 | 84.21
64 | 95.52
```

当 `microBatches = 64` 时，理想利用率能达到 95.52%。

但必须记住，这个理想公式忽略了跨卡通信耗时、各 Stage 负载不均以及调度切换开销。在真实集群里，整条流水线的步速取决于**最慢的那一个 Stage**，而不是所有 Stage 的平均速度。

## 32.4 GPipe 的隐含显存问题

按「全部 forward 跑完再全部 backward」的方式调度虽然简单，却带来一个隐蔽的显存问题：早先算完的那些 micro batch，它们的 Activation 和计算图不能释放，必须一直攒在显存里，直到整轮所有 micro batch 的前向结束、反向梯度终于一路传回来为止。

```java
Map<MicroBatchId, AutogradTape> pending = new HashMap<>();

for (MicroBatch micro : incoming) {
    TracedForward f = stage.forward(micro.hidden());
    pending.put(micro.id(), f.tape());
    sendNext(micro.id(), f.output());
}
```

虽然切小 micro batch 降低了单次运算量，却没能缩短早期微批次的缓存生命周期——微批次越多，Stage 0 同时压在手里的 `AutogradTape` 就越多。工程上常需要配合第 23 章的 Activation Checkpointing，把段内激活释放掉来救急。

## 32.5 1F1B：一前一后交替

能不能别等所有前向都跑完，就尽早开始反向、尽早把缓存腾出来？

1F1B（One Forward, One Backward）正是为此设计的调度策略：在最初的 warmup 阶段把流水线填满之后，每个 Stage 立刻进入「做一次 forward，紧接着做一次 backward」的交替节奏，最后在 drain 阶段收尾剩余的反向计算。和 GPipe 相比，它显著缩短了绝大多数 Activation 的生命周期，峰值显存随之下降。

用代数数据类型把本地调度序列表达出来，逻辑会非常清晰：

```java title="cs336/PipelineAction.java"
sealed interface PipelineAction permits ForwardAction, BackwardAction {
}

record ForwardAction(int microBatchId) implements PipelineAction {
}

record BackwardAction(int microBatchId) implements PipelineAction {
}
```

每个 Stage 按照预先排好的 `localSchedule` 依次执行即可：

```java
for (PipelineAction action : localSchedule) {
    switch (action) {
        case ForwardAction f -> forwardAndSend(f.microBatchId());
        case BackwardAction b -> backwardAndSend(b.microBatchId());
    }
}
```

不过，把这段示意循环写成真正可用的分布式调度器时，有两个关键坑必须避开：

- **避免环形死锁**：调度器必须严格保证数据依赖与收发顺序匹配，并配合异步通信完成跨 Stage 传输；一旦相邻两张卡互相阻塞在「先发还是先收」上，整条流水线就会永久卡死。
- **保持权重版本一致**：上述代码假设使用同步的全局 `optimizer.step()`，即等到所有 micro batch 的 `backward` 都完成之后再统一更新参数。如果每个 micro batch 算完就立刻改动参数，就会出现前向和反向读到不同版本权重的严重错误——除非你专门设计了多版本权重缓存和对应的异步算法语义。

## 32.6 Stage 不要只按层数平分

切分 Stage 时最常见的直觉是直接算 `numLayers / stages`，但这在真实模型上往往会导致严重的负载倾斜：

- Stage 0 多出了一张词表极大的 Embedding 表，最后一个 Stage 则多出 LM Head，两头的显存和计算负担都比中间 Stage 更重。
- 如果模型包含 MoE 层或特殊注意力层，不同层之间的计算耗时也未必一致。

因此切分 Stage 应该以实际 profile 的成本为准，而不是盲目按层数均分：

```java
record StageCost(
        long parameterBytes,
        double forwardMs,
        double backwardMs,
        long peakActivationBytes) {
}
```

理想的切分方案需要同时兼顾三件事：每个 Stage 都不超过单卡显存上限、各 Stage 的前向加反向耗时尽量均衡、跨 Stage 边界的激活通信流量在可接受范围内。以前面那个 `[2, 2048, 4096]` 的 BF16 激活为例，单次张量就是 `32 MiB`——每个 micro batch 在前向时跨边界发送一次激活，在反向时再发回一次同等大小（假设相同 dtype）的梯度。

## 32.7 3D Parallelism

当模型足够大、集群足够多时，Data Parallelism、Tensor Parallelism 和 Pipeline Parallelism 往往会同时上场，合称 3D 并行：

```java title="cs336/ParallelConfig.java"
public record ParallelConfig(int dp, int tp, int pp) {

    long worldSize() {
        return (long) dp * tp * pp;
    }
}
```

例如取 `dp = 2`、`tp = 2`、`pp = 4`，一共需要 `16` 个 Rank。这三类通信组各司其职：

- **TP 组**在同一个 Stage 内部协作完成矩阵切分与归约，通常放在单机高速互联内。
- **PP 组**沿着模型层数串联各个 Stage，跨节点传递激活与梯度。
- **DP 组**只负责同步「同一个 Stage、同一个 TP 分片」在不同模型副本之间的参数梯度。

算账时尤其要注意：决定全局有效 Batch 大小的乘数是 `dp`，而不是全部设备数 `worldSize`（`dp * tp * pp`）。把 `tp` 或 `pp` 误算进有效 Batch，是配置大规模训练最常出现的算术失误之一。

进一步阅读可参考 [GPipe](https://arxiv.org/abs/1811.06965) 与 [Megatron 大规模训练](https://arxiv.org/abs/2104.04473)。

下一章：哪怕只看普通的数据并行，每张卡也把参数、梯度和优化器状态完整复制了一份——如果连这些静态训练状态也按 DP Rank 切开分片，显存还能省下多少？

---
title: '一个矩阵，几张 GPU 共同相乘'
subtitle: 'Tensor Parallelism 与矩阵切分'
description: '从线性层的列切分与行切分推导局部张量、AllReduce 和 Transformer 中的通信位置。'
---

Data Parallelism 切开了样本，但每张卡仍拥有完整矩阵。Tensor Parallelism（TP）沿着矩阵维度切分参数，使同一个 Token 的计算可以由多张设备协作完成。

## 31.1 固定权重的数学约定

前文的 LinearLayer 按 PyTorch 习惯保存 [out,in] 权重。本章为方便描述使用已经转置后的数学矩阵 W：[in,out]。于是 X:[tokens,in]，Y = XW。实现时必须区分物理存储轴与数学轴。

```java title="cs336/Shard.java"
public record ShardSpec(int axis, int parts, int rank) {
    public ShardSpec {
        if (axis < 0 || parts <= 0 || rank < 0 || rank >= parts)
            throw new IllegalArgumentException();
    }
}
public record ShardedTensor(Tensor local, Shape globalShape, ShardSpec spec) {}
```

下面假设维度可均匀整除；工程实现可通过 padding 或不均匀切分处理余数。

## 31.2 Column Parallel：沿输出列切

把 W 的输出列分成两份：W0:[in,out/2]、W1:[in,out/2]。

```java
Tensor localOutput = x.matmul(localWeight);
// x: [T,in]，localWeight: [in,out/2]
```

每张设备拿到相同的 X，却只计算部分输出维度。完整 Y 就是沿最后一维拼接。

```mermaid title="Column Parallel Linear"
flowchart LR
  X["X: T×in"] --> A["× W0"]
  X --> B["× W1"]
  A --> C["Y0: T×out/2"]
  B --> D["Y1: T×out/2"]
  C --> E["concat / 可保持分片"]
  D --> E
```

```java
Tensor y = collectives.allGather(localOutput, tpGroup, -1);
```

如果下一层能直接消费分片，则根本不必 gather。反向时每张卡能得到自己的 dW，但 dX 是各输出列贡献之和，因此在复制输入的约定下需对 dX 做求和。

## 31.3 Row Parallel：沿输入行切

这次 W 按输入轴切为 W0,W1，同时把 X 按特征轴切为 X0,X1。

```java
Tensor partial = localInput.matmul(localWeight);
Tensor y = collectives.allReduceSum(partial, tpGroup);
```

手算例子：X=[2,3]，W=[[1,4],[2,5]]。

```java
Vector partial0 = Vector.of(2,8);
Vector partial1 = Vector.of(6,15);
Vector result = partial0.add(partial1); // [8,23]
```

```mermaid title="Row Parallel Linear"
flowchart LR
  A["X0 × W0"] --> C["Y partial 0"]
  B["X1 × W1"] --> D["Y partial 1"]
  C --> E["AllReduce SUM"]
  D --> E
```

Row parallel 的每个 partial 拥有完整输出维度，但是数值不完整。它需要 sum，不是 concat。若存在 bias，应在求和后加一次，不能每个 Rank 加完整 bias 再 AllReduce。

## 31.4 为什么 Transformer 的 FFN 正好适合？

```java
Tensor up = columnParallelUp.forward(x);
Tensor gate = columnParallelGate.forward(x);
Tensor hiddenShard = up.multiplyElementWise(gate.silu());
Tensor delta = rowParallelDown.forward(hiddenShard);
```

SwiGLU 的 up 与 gate 可以用相同的输出维度分片，SiLU 和乘法都是逐元素操作，所以中间结果不需要 gather。down 按输入分片后求和，最终恢复完整 Residual Stream。

假设 hiddenDim=4096、intermediateDim=11008、TP=4。每张卡保存两个 [4096,2752] 投影和一个 [2752,4096] 投影。无 bias 时每卡 FFN 参数为 33,816,576，而整个 FFN 为 135,266,304。

## 31.5 Attention 与 TP

Attention Head 之间可以独立计算。若 Head 数可整除 TP，QKV 可按 Head 切分，各卡执行局部 Attention，Wo 再用 row parallel 还原完整输出。GQA 的 Q/KV 分组需要考虑是否均匀切分 KV Heads；必要时部分 KV 复制而不是硬切为零个 head。

```java
record HeadPlacement(int firstQueryHead, int queryHeads,
                     int firstKvHead, int kvHeads) {}
```

残差和 Norm 通常需要完整的 hiddenDim；若进一步将激活沿序列维度分片（Sequence Parallelism），则需要配合 reduce-scatter/all-gather，且归一化的归约轴不能弄错。

## 31.6 通信为什么成为瓶颈？

一个 BF16 的 [B,T,D] 激活，B=2、T=2048、D=4096，占 32 MiB。对于复制残差的 TP，Attention 输出与 FFN 输出常各有一次前向 AllReduce；反向对应的输入梯度归约也产生通信。

TP 通信频繁发生在层内部，计算等待网络结果。它比 DP 更依赖高带宽低延迟的设备互联。跨机器网络往往更适合粗粒度 DP 或 Pipeline，具体仍应测量。

## 31.7 测试切分是不是数学等价

```java
Tensor reference = dense.forward(x);
Tensor distributed = tp.forward(x);
assertClose(reference, distributed, tolerance);
```

同时比较每一分片的 dW 与完整参考矩阵对应切片，以及聚合后的 dX。检查 bias、head 排列、stride、不同通信组、权重共享，不能只检查最后的 Loss。

本章只定义了分布式矩阵乘法的语义；设备间实际传输需要 NCCL 等后端。参考 [Megatron-LM](https://arxiv.org/abs/1909.08053)。

下一章：不切开每个矩阵，而是把不同的 Transformer 层交给不同 GPU。

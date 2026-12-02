---
title: '一个矩阵，几张 GPU 共同相乘'
subtitle: 'Tensor Parallelism 与矩阵切分'
description: '把同一个矩阵拆到多张 GPU 上共同相乘：从线性层的列切分与行切分出发，推导局部张量、AllReduce 归约，以及 Transformer 里的通信位置。'
---

上一章的 Data Parallelism（数据并行）切开了样本，但每张卡依然各自拿着一套完整的权重矩阵。当单层参数大到单卡放不下，或者我们希望多张卡一起加速同一条序列的计算时，就需要把矩阵本身也切开。

Tensor Parallelism（TP，张量并行）沿着矩阵维度切分参数，让同一个 Token 的一次矩阵乘法，由多张设备协同完成。

## 31.1 固定权重的数学约定

前文的 `LinearLayer` 沿用 PyTorch 习惯，按 `[out, in]` 的物理布局保存权重。本章为了推导矩阵切分更直观，统一写成已经转置后的数学矩阵 `W`，形状为 `[in, out]`。

在这个约定下，输入 `X` 的形状是 `[tokens, in]`，输出满足 `Y = XW`。实际编写算子时，务必分清物理存储轴和数学逻辑轴——把这两者混为一谈，是分布式线性层最容易踩的坑之一。

先用强类型定义「张量是如何被切分的」：

```java title="cs336/Shard.java"
public record ShardSpec(int axis, int parts, int rank) {

    public ShardSpec {
        if (axis < 0 || parts <= 0 || rank < 0 || rank >= parts) {
            throw new IllegalArgumentException();
        }
    }
}

public record ShardedTensor(
        Tensor local,
        Shape globalShape,
        ShardSpec spec) {
}
```

`ShardSpec` 记录了沿着哪一维切分（`axis`）、一共切几份（`parts`），以及当前设备拿着第几份（`rank`）；`ShardedTensor` 则把本卡持有的局部张量 `local` 与逻辑全局形状 `globalShape` 绑定在一起，避免后续运算忘记它只是整体的一部分。

后文默认相关维度都可以被设备数均匀整除；工程实现里若遇到余数，通常通过 padding 或不均匀切分来处理。

## 31.2 Column Parallel：沿输出列切

第一种切法叫 Column Parallel（列并行）：把权重矩阵 `W` 沿着输出列均匀切分成两份，即 `W0: [in, out / 2]` 和 `W1: [in, out / 2]`。

前向计算时，每张卡各自拿本地分片与完整输入相乘：

```java
// x: [T, in]，localWeight: [in, out / 2]
Tensor localOutput = x.matmul(localWeight);
```

注意这里每张设备拿到的是**同一份完整的输入 `X`**，但只负责算出其中一半的输出列。要把完整的 `Y` 拼回来，只需沿最后一维做拼接：

```mermaid title="Column Parallel Linear"
flowchart LR
  X["X: T×in"] --> A["× W0"]
  X --> B["× W1"]
  A --> C["Y0: T×out/2"]
  B --> D["Y1: T×out/2"]
  C --> E["concat / 可保持分片"]
  D --> E
```

在分布式原语里，这对应一次 `allGather`：

```java
Tensor y = collectives.allGather(localOutput, tpGroup, -1);
```

不过这里有个很关键的优化：如果下一层恰好能直接消费按最后一维切分好的张量，那么这一步 `allGather` 根本不用做，省掉一次通信。

反向传播时也要留意各自的分工：

- 每张卡可以直接算出自己那一份权重的梯度 `dW`，无需通信。
- 但完整输入 `X` 同时流向了所有输出列，因此输入梯度 `dX` 是各列分片贡献之和；在「输入 `X` 复制到各卡」的约定下，反向传播需要对 `dX` 做一次 `AllReduce` 求和。

## 31.3 Row Parallel：沿输入行切

第二种切法叫 Row Parallel（行并行）：这次把 `W` 沿着输入行切成 `W0` 和 `W1`，同时把输入 `X` 沿着特征轴切成对应的 `X0` 和 `X1`。

每张卡用自己的那半截输入乘以自己那半截权重，得到一个局部和，再通过 `allReduceSum` 把各卡结果加在一起：

```java
Tensor partial = localInput.matmul(localWeight);
Tensor y = collectives.allReduceSum(partial, tpGroup);
```

用一个手算小例子确认它和整块矩阵乘法完全等价。设 `X = [2, 3]`，`W = [[1, 4], [2, 5]]`，按输入维切成两份后：

```java
Vector partial0 = Vector.of(2, 8);
Vector partial1 = Vector.of(6, 15);
Vector result = partial0.add(partial1); // [8, 23]
```

```mermaid title="Row Parallel Linear"
flowchart LR
  A["X0 × W0"] --> C["Y partial 0"]
  B["X1 × W1"] --> D["Y partial 1"]
  C --> E["AllReduce SUM"]
  D --> E
```

注意区分两种并行的输出语义：

- **Column Parallel** 的每张卡算出的是完整数值的一部分列，还原时做 `concat`。
- **Row Parallel** 的每个 `partial` 已经拥有完整的输出维度，但数值只是局部累加和，因此还原时做的是 `AllReduce SUM`，绝不是 `concat`。
- **Bias 陷阱**：如果线性层带有 `bias`，必须在 `AllReduce` 求和**之后**再加一次；如果每个 Rank 先各自加上完整 `bias` 再做 `AllReduce`，最终结果就会多出 `tp - 1` 倍的偏置。

## 31.4 为什么 Transformer 的 FFN 正好适合？

把 Column Parallel 和 Row Parallel 串起来，正是 Transformer FFN 最经典的切分方式。

```java
Tensor up = columnParallelUp.forward(x);
Tensor gate = columnParallelGate.forward(x);
Tensor hiddenShard = up.multiplyElementWise(gate.silu());
Tensor delta = rowParallelDown.forward(hiddenShard);
```

这段结构之所以严丝合缝，原因有三点：

1. SwiGLU 的 `up` 和 `gate` 两个投影都按相同的输出维度分片，中间结果形状完全对齐。
2. `silu()` 和 `multiplyElementWise` 都是逐元素操作，只在同一个特征下标内部运算，不需要跨分片交换数据，因此 `up` 和 `gate` 之后**不需要** `allGather`。
3. 紧接着的 `rowParallelDown` 刚好接收沿特征轴切分的 `hiddenShard`，在末尾通过一次 `allReduceSum` 恢复出完整的 Residual Stream 增量 `delta`。

我们来算一笔具体参数账。假设 `hiddenDim = 4096`、`intermediateDim = 11008`、`TP = 4`：

- 整个 FFN（无 bias）包含两个 `[4096, 11008]` 投影和一个 `[11008, 4096]` 投影，合计 `135,266,304` 个参数。
- 切到 `TP = 4` 后，每张卡只需保存两个 `[4096, 2752]` 投影和一个 `[2752, 4096]` 投影，单卡 FFN 参数降为 `33,816,576` 个，刚好是原来的四分之一。

## 31.5 Attention 与 TP

和 FFN 类似，Attention 中的各个 Head 之间也是相互独立的。

当 Head 数量能整除 `TP` 时，可以把 `Wq`、`Wk`、`Wv` 按 Head 切分（等价于 Column Parallel），让每张卡独立跑完自己那几个 Head 的局部 Attention，最后再由输出投影 `Wo` 用 Row Parallel 把结果归约回完整的隐藏维度。

可以用一个轻量的放置描述记录每张卡分到了哪些 Head：

```java
record HeadPlacement(
        int firstQueryHead,
        int queryHeads,
        int firstKvHead,
        int kvHeads) {
}
```

不过在实际切分 Attention 时，还有两处细节容易出错：

- **GQA 的 KV Head 对齐**：在分组查询注意力（GQA）中，KV Head 往往少于 Query Head，需要核对 KV Head 是否能均匀切分到所有 TP Rank；如果 KV Head 数小于 TP 路数，宁可把同一份 KV 复制到需要它的几张卡上，也不能硬切出零个 Head。
- **残差、Norm 与 Sequence Parallelism**：普通的残差连接和 `RMSNorm` 都需要读取完整的 `hiddenDim`；如果为了进一步省激活显存而把激活沿序列维度切分（即 Sequence Parallelism），通信原语就要换成 `reduce-scatter` 和 `all-gather`，并且务必检查归一化的归约轴没有弄错。

## 31.6 通信为什么成为瓶颈？

先看一次通信要搬运多少字节。

对于一个 BF16 的 `[B, T, D]` 激活张量，取 `B = 2`、`T = 2048`、`D = 4096`，单次张量大小就是 `32 MiB`。在「残差在各卡保持完整副本」的经典 TP 方案里，每层 Attention 输出和 FFN 输出通常各需要一次前向 `AllReduce`；到了反向传播，对应的输入梯度归约同样会产生通信开销。

与数据并行不同，TP 的通信直接嵌在每一层的内部计算路径上——算完上半截必须等网络把结果汇总过来，才能接着往下算。

正因为计算在等网络，TP 比 DP 更依赖高带宽、低延迟的设备互联（例如单机内部的 NVLink）。一旦跨出单机走节点间网络，通常更适合粒度更粗的 DP 或 Pipeline 并行；当然，具体到自己的集群拓扑，最终还是应当通过实测来定。

## 31.7 测试切分是不是数学等价

写完分布式线性层和 Attention 切分后，最直接的校验是与单卡 Dense 参考实现对齐数值：

```java
Tensor reference = dense.forward(x);
Tensor distributed = tp.forward(x);
assertClose(reference, distributed, tolerance);
```

但只检查前向输出，或者只看最后的 Loss 曲线，远远不够。一份可靠的等价性测试至少应该覆盖：

- 每张卡局部算出的权重梯度 `dW`，是否与完整参考矩阵对应切片的 `dW` 一致。
- 聚合后的输入梯度 `dX`，是否与参考实现的 `dX` 一致。
- `bias` 归约位置、Head 排列顺序、`stride` 连续性、不同通信组（`ProcessGroup`）隔离，以及权重共享时的梯度处理。

需要说明的是，本章只定义了分布式矩阵乘法的语义与边界；设备间真正的数据搬运，需要接入 NCCL 等底层通信后端。进一步细节可参考 [Megatron-LM](https://arxiv.org/abs/1909.08053)。

下一章：不把每个矩阵横向纵向切碎，而是把不同的 Transformer 层整块交给不同的 GPU——这就是 Pipeline Parallelism。

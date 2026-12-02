---
title: '先决定花多少算力，再决定模型多大'
subtitle: '参数、数据、计算预算与模型配置'
description: '从架构配置算出真实参数量，再把 GPU 时间换算成 FLOPs 预算与训练步数，明确预算与数据的硬边界。'
---

前面一卷解决了「怎么把模型跑起来」。但在现实的工程与研究里，**能跑得动，不代表值得这样跑**。

假如手里只有一笔固定的算力资源，正确的顺序不是先拍脑袋定一个「十亿参数模型」，而是先定义清楚总计算预算，再去反推模型的深度、宽度和训练数据量。

## 34.1 定义模型配置

在算预算之前，先把 Dense Decoder 的架构参数固定成一个不可变的配置类型，直接由代码算出精确的参数量：

```java title="cs336/DenseConfig.java"
public record DenseConfig(
        int vocabSize,
        int layers,
        int hiddenDim,
        int queryHeads,
        int kvHeads,
        int headDim,
        int intermediateDim,
        boolean tiedEmbedding) {

    public DenseConfig {
        if (vocabSize <= 0 || layers <= 0 || hiddenDim <= 0
                || queryHeads <= 0 || kvHeads <= 0 || headDim <= 0
                || intermediateDim <= 0 || queryHeads % kvHeads != 0) {
            throw new IllegalArgumentException();
        }
    }

    long embeddingParams() {
        return (long) vocabSize * hiddenDim * (tiedEmbedding ? 1 : 2);
    }

    long attentionParams() {
        return 2L * hiddenDim * headDim * (queryHeads + kvHeads);
    }

    long ffnParams() {
        return 3L * hiddenDim * intermediateDim;
    }

    long totalParams() {
        return embeddingParams()
                + layers * (attentionParams() + ffnParams() + 2L * hiddenDim)
                + hiddenDim;
    }
}
```

这里明确一下该配置背后的架构假设，避免与具体变体混淆：

- **无偏置 Dense Decoder**：所有线性层不设 `bias`，每个 Transformer Block 包含 2 个 `RMSNorm`，网络末尾再加 1 个最终 `RMSNorm`。
- **Attention 与 FFN**：注意力使用 GQA，参数来自 `Wq`、`Wk`、`Wv`、`Wo` 四个投影矩阵（`Wq` 与 `Wo` 各自占 `hiddenDim * headDim * queryHeads`，`Wk` 与 `Wv` 各自占 `hiddenDim * headDim * kvHeads`，合计正好是 `2L * hiddenDim * headDim * (queryHeads + kvHeads)`）；FFN 使用 SwiGLU 的三个矩阵。
- **未计入项**：不包含可选的 QK Norm、其他附加投影或任何 MoE 专家参数；RoPE 旋转位置编码没有额外的可训练参数。

代入一组具体超参数试算一次：

```java
var config = new DenseConfig(16384, 12, 512, 8, 8, 64, 1408, true);
long n = config.totalParams(); // 46,936,576
```

把各项拆开核对一遍：

- **Embedding**：`16384 × 512 = 8,388,608`（因 `tiedEmbedding` 为 `true`，与 LM Head 共享同一张表）。
- **单层 Attention**：`2 × 512 × 64 × (8 + 8) = 1,048,576`。
- **单层 FFN**：`3 × 512 × 1408 = 2,162,688`。
- **单层 Norm**：`2 × 512 = 1,024`。
- **总参数量**：`12 × (1,048,576 + 2,162,688 + 1,024) + 8,388,608 + 512 = 46,936,576`。

工程上算账，务必以实际架构表达式算出的 `totalParams()` 为准，不要把「50M 模型」这类口头简称当成精确参数量。

## 34.2 FLOPs 是预算，而不是参数量

对于 Dense Transformer，每处理一个训练 Token（含一次前向和一次反向），计算量大约是 `6N` FLOPs（前向约 `2N`，反向约 `4N`）。于是总计算量近似满足 `C ≈ 6ND`：

```java title="cs336/ComputeBudget.java"
public record ComputeBudget(double flops) {

    long tokensFor(long activeParameters) {
        return (long) Math.floor(flops / (6.0 * activeParameters));
    }
}
```

假设总预算锁定在 `6e17` FLOPs，我们看看不同的模型参数量 `N` 与训练 Token 数 `D` 如何此消彼长：

```data title="固定计算预算的 N/D 组合" bars="训练 Token 百万"
参数百万 | 训练 Token 百万
25 | 4000
50 | 2000
100 | 1000
200 | 500
```

表格里的每一行都消耗了大致相同的 `6ND` 算力。在预算锁死的前提下，模型每增大一倍，能喂给它的训练 Token 就必须减半。因此，一味追求参数量最大，往往并不是给定算力下的最优解。

## 34.3 从 GPU 时间转换成计算预算

现实中我们手里握着的通常不是抽象的 FLOPs，而是「几张卡能用几小时」。要把时间折算成有效模型计算量，必须乘上硬件利用率 MFU（Model FLOPs Utilization）：

```java title="cs336/RunBudget.java"
public record RunBudget(
        int devices,
        double peakFlopsPerSecond,
        double expectedMfu,
        double gpuSecondsPerDevice) {

    double modelFlops() {
        return devices * peakFlopsPerSecond * expectedMfu * gpuSecondsPerDevice;
    }
}
```

举个教学例子：假设一台虚构设备的理论峰值算力为 `60 TFLOP/s`，实际能跑出的 MFU 为 `20%`，单台设备可用 `10 小时`（`36,000 秒`）。

代入可得模型计算预算约为 `4.32e17 FLOPs`。按 `6N` 口径估算，一个 `50M` 参数的模型大约可以训练 `1.44B` 个 Token；如果实际跑起来 MFU 只有 `10%`，可用数据预算就会直接减半。

需要特别说明，这只是估算逻辑的示意，**不是任何云服务的真实 GPU 配额或性能承诺**。真正开训之前，应该先用目标配置试跑几十到几百步，直接测出实际的 `tokens/s`，再用实测吞吐反推整轮训练要花多久——同时别忘了把数据准备、定期评估、存储和失败重跑的开销也留进预算里。

## 34.4 用 Effective Batch 换算训练步数

有了目标训练 Token 数 `trainingTokens`，结合序列长度和并行度，就能把训练规划转换成具体的 Optimizer 更新次数：

```java
record TrainingPlan(
        long trainingTokens,
        int sequenceLength,
        int microBatch,
        int accumulation,
        int dataParallel) {

    long tokensPerUpdate() {
        return (long) sequenceLength * microBatch * accumulation * dataParallel;
    }

    long fullUpdates() {
        return trainingTokens / tokensPerUpdate();
    }
}
```

若每次全局更新处理 `8192` 个 Token，训练 `1B` Token 大约需要 `122,070` 个完整的 optimizer step。

写训练循环时有两处细节容易出错：

- **末尾零头的处理口径**：总 Token 未必刚好整除 `tokensPerUpdate()`，最后一个不满整步的 batch 是丢弃、补齐，还是缩短最后一步，必须在配置里提前定死。
- **Scheduler 的步数单位**：学习率调度器应该以**完整的 `optimizer.step()` 次数**或**已训练 Token 数**为准；如果错误地按 `microBatch` 次数去步进学习率，在开启梯度累积时学习率会提前 `accumulation` 倍衰减完。

## 34.5 深度与宽度的影响

如果我们暂时固定隐藏维度 `D`、取 FFN 宽度约为 `8D / 3`、使用标准 MHA，那么每一层主体（Attention + FFN）的参数量大约是 `12D²`，`L` 层主体总共约 `12LD²`：

```java
long bodyParams(int layers, int width) {
    return 12L * layers * width * width;
}
```

从这个平方关系可以看出：**深度翻倍，主体参数约翻倍；而宽度翻倍，主体参数会变成四倍**。

即便总参数量 `N` 相近，「深而窄」和「浅而宽」两个架构在实际训练中也完全不同：它们的流水线/张量并行切分方式、梯度传播路径、表达能力以及 GPU 实际吞吐都有明显差异。此外，调整 `headDim`、词表大小、GQA 分组比例或 FFN 扩张倍数，都会进一步改变真实的算力与显存账本。

## 34.6 训练数据量不是独立文本数量

公式 `C ≈ 6ND` 里的 `D`，统计的是**训练过程中实际处理并参与损失计算的 Token 总数**，而不是语料库里去重后的独立文本量。

把一份 `10M` Token 的语料反复循环训练 `100` 遍，消耗的计算量确实相当于处理 `1B` Token，但这绝不等于模型见过了 `1B` 条新鲜知识。重复率过高会改变边际收益和验证集损失走势，Scaling Laws 背后隐含的数据分布条件在工程上不能忽视。

## 34.7 资源契约先行

在启动实验前，把所有硬件与数据硬约束写成一个预算契约，是一个非常好的工程习惯：

```java
record ExperimentBudget(
        double maxModelFlops,
        long maxPeakBytes,
        long maxWallSeconds,
        long availableUniqueTokens) {
}
```

所有候选模型必须先过显存上限、时间上限和可用独立 Token 数这几关，才有资格比较验证集质量。同时，实验账本里应当老实记录实际训练 Token、FLOPs 统计口径以及软硬件版本——而且记住，**训练半途失败或发散的实验同样烧掉了算力**，决不能只在报告里统计成功的那几次。

下一章：有了预算模型之后，我们进一步用实验数据拟合 Loss 关于 `N` 与 `D` 的幂律函数，推导固定算力下最优的参数与数据分配。

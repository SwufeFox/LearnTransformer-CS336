---
title: '先决定花多少算力，再决定模型多大'
subtitle: '参数、数据、计算预算与模型配置'
description: '从架构配置计算实际参数量、Token 吞吐、训练步数与预算约束。'
---

前面学习了如何让模型跑得起来。但能运行不代表值得运行。假如只有固定的计算资源，我们应该先定义预算，再选择模型深度、宽度和训练数据量。

## 34.1 定义模型配置

```java title="cs336/DenseConfig.java"
public record DenseConfig(int vocabSize,int layers,int hiddenDim,
    int queryHeads,int kvHeads,int headDim,int intermediateDim,
    boolean tiedEmbedding) {
    public DenseConfig {
        if (vocabSize <= 0 || layers <= 0 || hiddenDim <= 0 ||
            queryHeads <= 0 || kvHeads <= 0 || headDim <= 0 ||
            intermediateDim <= 0 || queryHeads % kvHeads != 0)
            throw new IllegalArgumentException();
    }
    long embeddingParams() {
        return (long)vocabSize*hiddenDim*(tiedEmbedding ? 1 : 2);
    }
    long attentionParams() {
        return 2L*hiddenDim*headDim*(queryHeads+kvHeads);
    }
    long ffnParams() { return 3L*hiddenDim*intermediateDim; }
    long totalParams() {
        return embeddingParams() + layers*(attentionParams()+ffnParams()
            +2L*hiddenDim) + hiddenDim;
    }
}
```

这里是假设无 bias、每 Block 两个 RMSNorm、最终一个 RMSNorm，使用 GQA 与 SwiGLU 的 Dense Decoder。Attention 参数来自 Wq、Wk、Wv、Wo；不包括可选的 QK Norm、其他投影及任何 MoE。RoPE 没有额外可训练参数。

```java
var config = new DenseConfig(16384,12,512,8,8,64,1408,true);
long n = config.totalParams(); // 46,936,576
```

计算一下：Embedding 8,388,608；每层 Attention 1,048,576；FFN 2,162,688；Norm 1,024；总计 12×3,212,288+8,388,608+512=46,936,576。实际以表达式计算为准，避免将模型名称（例如 50M）当成精确参数数目。

## 34.2 FLOPs 是预算，而不是参数量

```java title="cs336/ComputeBudget.java"
public record ComputeBudget(double flops) {
    long tokensFor(long activeParameters) {
        return (long)Math.floor(flops/(6.0*activeParameters));
    }
}
```

假设预算为 6e17 FLOPs：

```data title="固定计算预算的 N/D 组合" bars="训练 Token 百万"
参数百万 | 训练 Token 百万
25 | 4000
50 | 2000
100 | 1000
200 | 500
```

每行都满足近似的 6ND。增加模型大小，就必须减少训练 Token；单独追求参数最多往往不是计算最优选择。

## 34.3 从 GPU 时间转换成计算预算

```java title="cs336/RunBudget.java"
public record RunBudget(int devices,double peakFlopsPerSecond,
                        double expectedMfu,double gpuSecondsPerDevice) {
    double modelFlops() {
        return devices*peakFlopsPerSecond*expectedMfu*gpuSecondsPerDevice;
    }
}
```

虚构设备峰值 60 TFLOP/s、实际 MFU 20%、单设备可用 10 小时。模型预算约为 4.32e17 FLOPs。50M 参数按 6N 估计，可训练约 1.44B Token。若实际 MFU 只有 10%，数据预算直接减半。

这不是任何云服务的真实 GPU 配额或性能承诺。应该先运行几十到几百步，直接测 tokens/s，再利用这个值估计完成预算需要多少时间。数据准备、评估、存储和失败恢复也要占用预算。

## 34.4 用 Effective Batch 换算训练步数

```java
record TrainingPlan(long trainingTokens,int sequenceLength,
    int microBatch,int accumulation,int dataParallel) {
    long tokensPerUpdate() {
        return (long)sequenceLength*microBatch*accumulation*dataParallel;
    }
    long fullUpdates() { return trainingTokens/tokensPerUpdate(); }
}
```

若每步 8192 Token，训练 1B Token 大约需要 122070 个完整 optimizer step。最后不满一个 batch 的数据如何处理要明确：丢弃、补齐或缩短最后一步。Scheduler 应以 optimizer step 或已训练 Token 为单位，不要用 micro batch 数错误缩短训练。

## 34.5 深度与宽度的影响

固定隐藏维度 D、FFN 宽度约 8D/3、标准 MHA，则每层主要参数约 12D²。L 层主体约 12LD²。

```java
long bodyParams(int layers,int width) {
    return 12L*layers*width*width;
}
```

深度翻倍，参数约翻倍；宽度翻倍，主体参数约变四倍。固定参数预算下，深而窄与浅而宽可以有相近的 N，但训练并行、梯度路径、表示能力和实际吞吐并不相同。调整 headDim、词表、GQA、FFN 比例会进一步改变预算。

## 34.6 训练数据量不是独立文本数量

D 统计实际处理且参与目标的 Token。10M Token 的语料循环 100 次，计算量相当于处理 1B Token，却不等于拥有 1B 新鲜 Token。重复率、语料质量和验证集损失会改变回报，Scaling Laws 的数据分布条件不能忽略。

## 34.7 资源契约先行

```java
record ExperimentBudget(double maxModelFlops,long maxPeakBytes,
    long maxWallSeconds,long availableUniqueTokens) {}
```

候选模型首先通过显存和预算约束，之后才能比较质量；记录实际训练 token、估算 FLOPs 口径、硬件与软件配置。训练失败的计算也属于消耗，不能只把成功实验记入预算。

下一章：用实验数据拟合 Loss 关于 N 与 D 的函数，推导计算最优的规模分配。

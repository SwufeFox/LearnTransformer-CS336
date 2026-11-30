---
title: 梯度可以加，参数不能动：用强类型 Java 重讲 CS336（二十二）
description: 显存只够跑 2 条序列，却想按 64 条更新。梯度可加是数学，step() 的位置是纪律——累积期间参数一动，那 32 次就是 32 次小 Batch 训练，AdamW 的状态也会被更新 32 遍。
date: 2026-12-21
category: CS336
tags:
  - Java
  - CS336
  - 梯度累积
  - 训练系统
---

上一课我们已经完成了基本训练循环。

从这一课开始进入 CS336 的系统优化部分：硬件不够的时候，怎么把训练效果保住？

先解决 BatchSize 被显存卡住的问题。

## 第二十二课：Gradient Accumulation 梯度累积

### 22.1 区分三种 BatchSize

过去我们只有一个配置：

```java
int batchSize = 64;
```

现在把它拆成三个概念：

```java title="cs336/BatchConfig.java"
public record BatchConfig(
        int microBatchSize,
        int accumulationSteps,
        int dataParallelSize) {

    public long effectiveBatchSize() {
        return (long) microBatchSize
                * accumulationSteps
                * dataParallelSize;
    }
}
```

| 类型 | 含义 |
| --- | --- |
| Micro Batch | 单张 GPU 一次前向和反向处理的样本数 |
| Accumulation Steps | 每次参数更新前累积多少次梯度 |
| Effective Batch | 一次参数更新实际使用的样本总数 |

暂时不考虑多 GPU：

```java
BatchConfig config = new BatchConfig(2, 32, 1);

config.effectiveBatchSize();
// 64
```

GPU 每次只处理两条序列，但每次参数更新仍然用上了 64 条序列的信息。

### 22.2 为什么梯度可以累积？

先不看语言模型。

一个只有单参数的模型：

```java
double weight = 2.0;

double forward(double input) {
    return weight * input;
}
```

两个训练样本：

```java title="cs336/Sample.java"
public record Sample(double input, double target) {
}

Sample a = new Sample(3.0, 12.0);
Sample b = new Sample(1.0, 6.0);
```

损失函数：

```java
double loss(Sample sample, double weight) {

    double error = weight * sample.input() - sample.target();

    return error * error;
}
```

梯度：

```java
double gradient(Sample sample, double weight) {

    double error = weight * sample.input() - sample.target();

    return 2.0 * error * sample.input();
}
```

分别算：

```java
gradient(a, 2.0); // -36.0

gradient(b, 2.0); // -8.0
```

一次处理两个样本、用平均 Loss：

```java
double batchLoss = (loss(a, weight) + loss(b, weight)) / 2;
```

这个平均 Loss 的梯度就是：

```java
double batchGradient = (gradient(a, weight) + gradient(b, weight)) / 2;

// -22.0
```

求导是线性运算：

```text
gradient(mean(losses)) == mean(gradients(losses))
```

这就是梯度累积成立的数学基础。

### 22.3 两种训练方案

方案 A：真正的大 Batch。

```java
optimizer.zeroGrad();

Loss loss = model.forwardBatch(batch);

loss.backward();

optimizer.step();
```

方案 B：梯度累积。

```java
optimizer.zeroGrad();

for (TrainingBatch microBatch : microBatches) {

    Loss loss = model.forwardBatch(microBatch);

    loss.divide(accumulationSteps).backward();
}

optimizer.step();
```

```sketch title="两条路，一次更新" note="区别不在数学，在这 32 次里参数有没有被碰过。"
<svg viewBox="0 0 704 260">
  <rect class="panel" x="0" y="0" width="704" height="260" rx="10"/>
  <text class="caps" x="24" y="32">方案 A · 一次大 Batch</text>
  <text class="caps" x="390" y="32">方案 B · 梯度累积</text>
  <g class="node plain"><rect x="24" y="56" width="250" height="40" rx="4"/><text class="mid" x="149" y="80">64 样本</text></g>
  <path class="edge" d="M149 96 V114" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="24" y="116" width="250" height="40" rx="4"/><text class="mid" x="149" y="140">Forward + Backward × 1</text></g>
  <path class="edge" d="M149 156 V174" marker-end="url(#arrow)"/>
  <g class="node violet"><rect x="24" y="176" width="250" height="40" rx="4"/><text class="mid" x="149" y="200">Optimizer.step() × 1</text></g>
  <g class="node plain"><rect x="390" y="56" width="250" height="40" rx="4"/><text class="mid" x="515" y="80">2 样本 × 32 次</text></g>
  <path class="edge" d="M515 96 V114" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="390" y="116" width="250" height="40" rx="4"/><text class="mid" x="515" y="140">Forward + Backward × 32，梯度累加</text></g>
  <path class="edge" d="M515 156 V174" marker-end="url(#arrow)"/>
  <g class="node violet"><rect x="390" y="176" width="250" height="40" rx="4"/><text class="mid" x="515" y="200">Optimizer.step() × 1</text></g>
  <text class="small" x="24" y="240">两边都只更新一次参数；右边多做了 31 次前向反向，但参数一次都没动。</text>
</svg>
```

关键是：整个累积期间，模型参数保持不变。

### 22.4 一个极其重要的区别

下面两种写法不等价。

错误实现：

```java
for (TrainingBatch microBatch : microBatches) {

    optimizer.zeroGrad();

    Loss loss = model.forwardBatch(microBatch);

    loss.backward();

    optimizer.step();
}
```

正确实现：

```java
optimizer.zeroGrad();

for (TrainingBatch microBatch : microBatches) {

    Loss loss = model.forwardBatch(microBatch);

    loss.divide(accumulationSteps).backward();
}

optimizer.step();
```

区别就在 `optimizer.step()` 的位置。

第一种每次反向传播后都改了参数，于是第二次前向用的是一个不同的模型——它根本没在累积同一个梯度。

第二种始终在相同参数位置计算梯度，等全部梯度到齐才更新。

所以：

```java
train(batchSize = 2, steps = 32);
```

不等价于：

```java
train(batchSize = 64, steps = 1);
```

尤其对 AdamW：前者会把 First Moment、Second Moment 和 `step` 计数器更新 32 次，后者只更新一次。学习率调度也会按 32 步而不是 1 步推进。

### 22.5 为什么 Loss 要除以 accumulationSteps？

假设四个 Micro Batch 分别给出：

```java
double[] gradients = {-12.0, -8.0, -4.0, -8.0};
```

直接累加：

```java
double gradient = sum(gradients);

// -32.0
```

而我们要的是平均梯度：

```java
double gradient = sum(gradients) / 4;

// -8.0
```

所以：

```java
loss.divide(4).backward();
```

它是在反向传播之前，把这条计算路径的梯度贡献先缩小为四分之一。

前提是每个 Micro Batch 大小相同、有效 Token 数也相同。

这个除法不是可选的——漏掉它，等价学习率就等于偷偷乘了 `accumulationSteps`。

### 22.6 不等长 Batch 的隐藏陷阱

真实数据常有 Padding，各 Micro Batch 的有效 Token 数不一样：

```java title="cs336/MicroBatchResult.java"
public record MicroBatchResult(Loss meanLoss, int validTokens) {
}
```

| Micro Batch | 有效 Token | 平均 Loss |
| --- | --- | --- |
| A | 1000 | 2.0 |
| B | 200 | 5.0 |

直接平均两个 Loss：

```java
double wrong = (2.0 + 5.0) / 2;

// 3.5
```

但按每个有效 Token 平均，正确答案是：

```java
double correct = (1000 * 2.0 + 200 * 5.0) / 1200.0;

// 2.5
```

梯度同理。通用写法要按有效 Token 数加权：

```java
long totalTokens = countValidTokens(microBatches);

optimizer.zeroGrad();

for (TrainingBatch batch : microBatches) {

    Loss meanLoss = model.forwardBatch(batch);

    double coefficient = (double) batch.validTokens() / totalTokens;

    meanLoss.multiply(coefficient).backward();
}

optimizer.step();
```

`3.5` 和 `2.5` 差 40%，而这个错误不会报错、不会 NaN，只会让训练「稍微慢一点」。

语言模型通常以 Token 为单位统计，不是以 Batch 为单位。

### 22.7 梯度累积节省了什么显存？

```java title="cs336/TrainingMemory.java"
public record TrainingMemory(
        long weights,
        long gradients,
        long optimizerStates,
        long activations,
        long temporaryBuffers) {
}
```

梯度累积主要减小的是 `activations`——前向时为反向保存的中间结果。

```sketch title="被压缩的只有一块" note="比例仅为示意。每次反向结束后释放本次的激活，梯度要一直留着。"
<svg viewBox="0 0 704 240">
  <rect class="panel" x="0" y="0" width="704" height="240" rx="10"/>
  <text class="caps" x="24" y="30">MEMORY FOOTPRINT</text>
  <g class="node plain"><rect x="140" y="176" width="80" height="20" rx="2"/></g>
  <g class="node plain"><rect x="140" y="156" width="80" height="20" rx="2"/></g>
  <g class="node plain"><rect x="140" y="116" width="80" height="40" rx="2"/></g>
  <g class="node orange"><rect x="140" y="46" width="80" height="70" rx="2"/></g>
  <text class="small" x="232" y="192">参数</text>
  <text class="small" x="232" y="171">梯度</text>
  <text class="small" x="232" y="141">优化器状态</text>
  <text class="small" x="232" y="86">Activation</text>
  <text class="small" x="140" y="218">完整 Batch</text>
  <g class="node plain"><rect x="380" y="176" width="80" height="20" rx="2"/></g>
  <g class="node plain"><rect x="380" y="156" width="80" height="20" rx="2"/></g>
  <g class="node plain"><rect x="380" y="116" width="80" height="40" rx="2"/></g>
  <g class="node orange"><rect x="380" y="96" width="80" height="20" rx="2"/></g>
  <text class="small" x="472" y="192">参数</text>
  <text class="small" x="472" y="171">梯度</text>
  <text class="small" x="472" y="141">优化器状态</text>
  <text class="small" x="472" y="110">Activation</text>
  <text class="small" x="380" y="218">梯度累积</text>
</svg>
```

要注意的是：梯度累积不减少参数、梯度和 AdamW 状态本身。

如果光是加载权重和优化器就已经 OOM，把 Micro Batch 压到 1 也救不回来——第二十课那 14.9 GiB 一分没少。

### 22.8 低显存训练模拟

```stats title="Micro 2 × Accum 32 × 1 GPU" meta="SequenceLength 1024" note="单 GPU、固定长度、所有 Token 都参与训练。"
## Batch 配置
Micro Batch | 2 | 单次前向的序列数
Accumulation Steps | 32 | 每次更新的累积次数
Effective Batch | 64 | 2 × 32 × 1
## Token 规模
每次 Forward | 2,048 | 2 × 1024
每次更新 | 65,536 | 2048 × 32
## 调用次数
Backward | 32 | 每次参数更新
Optimizer.step() | 1 | 每次参数更新
```

它不减少总 FLOPs，反而可能因为 Micro Batch 太小而降低 GPU 利用率、增加 Kernel Launch 开销。

梯度累积是用执行时间和吞吐换显存，不是免费午餐。

### 22.9 完整训练循环

```java title="cs336/TrainLoop.java"
for (long step = 1; step <= totalSteps; step++) {

    optimizer.zeroGrad();

    double totalLoss = 0.0;

    for (int i = 0; i < accumulationSteps; i++) {

        TrainingBatch batch = dataLoader.next();

        BatchLogits logits = model.forward(batch.input());

        Loss loss = crossEntropy.forward(logits, batch.target());

        totalLoss += loss.value();

        loss.divide(accumulationSteps).backward();
    }

    clipGradNorm(model.parameters(), 1.0);

    double lr = scheduler.get(step);

    optimizer.step(lr);

    monitor.record(step, totalLoss / accumulationSteps, lr);
}
```

三个组件的执行频率不同，这点必须记清楚：

| 操作 | 执行频率 |
| --- | --- |
| Forward / Backward | 每个 Micro Batch |
| Gradient Clipping | 每次累积完成后 |
| Optimizer / Scheduler | 每次参数更新 |

这里假设各 Micro Batch 的有效 Token 数相同。此前的教学 Autograd 还要改梯度清零逻辑，让不同计算图能向同一个 `Parameter` 累积。

另外，数学等价不等于逐位相同：浮点加法顺序、Dropout 随机数、跨样本运算都会让结果有微小差异。

### 22.10 下一个问题

梯度累积减少了同时存在的 Activation。

但即使 Micro Batch 压到 1，一条序列穿过几十层 Transformer，仍然要保存大量中间结果。

```java
Activation activation = layer.forward(input);

cache.save(activation);
```

为什么必须保存？因为反向传播要用。

可参数在 Forward 和 Backward 之间并没有变——那为什么不能在需要时重算一遍？

```java
cache.discard(activation);

// Backward 时
Activation activation = layer.forward(input);
```

下一课：Activation Checkpointing（激活值检查点）与 Recomputation（重计算）。

这是我们第一次正式研究如何主动增加 FLOPs 来换显存——以及这笔交换在什么位置不划算。
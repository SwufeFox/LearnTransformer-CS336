---
title: 模型是怎么练炸的：用强类型 Java 重讲 CS336（二十一）
description: 学习率不是常数，而是一条曲线：先 warmup 爬上去，再余弦降下来。梯度裁剪要按整条梯度向量的长度缩放，而不是逐元素截断——否则方向就变了。最后把「练炸了」拆成六种可以分别观测的故障。
date: 2026-12-20
category: CS336
tags:
  - Java
  - CS336
  - 学习率调度
  - 梯度裁剪
---

上一课我们已经实现了 AdamW。

但它仍然依赖一个外部参数：

```java
double learningRate = 0.0003;
```

这个参数决定每一次更新的整体幅度。今天研究：为什么它需要变，以及模型究竟为什么会练炸。

## 第二十一课：训练稳定性与学习率调度

### 21.1 Learning Rate 的本质

把 AdamW 的计算简化：

```java
Tensor direction = adam.computeDirection(gradient);

Tensor delta = direction.multiply(learningRate);

parameter = parameter.subtract(delta);
```

Adam 决定更新方向和各参数的相对更新尺度，Learning Rate 决定整体移动幅度。

两者的职责可以彻底分离：

```java title="cs336/Scheduling.java"
public interface UpdateDirection {

    Tensor compute(Parameter parameter);
}

public interface LearningRateScheduler {

    double get(long step);
}
```

Optimizer 不再持有固定学习率，而是在每次更新前问 Scheduler：

```java
double lr = scheduler.get(currentStep);

optimizer.step(lr);
```

这就是 Learning Rate Scheduling（学习率调度）。

### 21.2 为什么训练早期需要 Warmup？

回顾 Adam 的两个状态：

```java
Tensor firstMoment;
Tensor secondMoment;
```

训练刚开始时：参数是随机初始化的，历史梯度统计还没建立，不同层的梯度尺度可能差很多。

此时直接用大学习率，容易发生不稳定的更新。

所以让学习率从很小的值逐渐上升：

```java title="cs336/WarmupConfig.java"
public record WarmupConfig(long warmupSteps, double peakLearningRate) {
}
```

```java title="cs336/Warmup.java"
static double warmup(long step, WarmupConfig config) {

    double progress = Math.min(
            1.0,
            (double) step / config.warmupSteps());

    return config.peakLearningRate() * progress;
}
```

假设 `warmupSteps = 1000`、`peak = 3e-4`：

| Step | Learning Rate |
| --- | --- |
| 0 | 0 |
| 100 | 0.00003 |
| 250 | 0.000075 |
| 500 | 0.00015 |
| 1000 | 0.0003 |

Warmup 没有改模型架构，也没有改 Loss。它只是在训练早期限制更新幅度。

### 21.3 为什么训练后期需要降低学习率？

假设正在优化：

```java
double loss(double weight) {
    return Math.pow(weight - 4.0, 2);
}
```

参数离最优解很远时，大更新没问题；但接近一个较好的解之后，大学习率会让参数反复震荡，随机梯度的噪声也会持续把它推离。

所以希望训练分三段：早期稳定、中期快跑、后期收敛。

这是一种常见策略，不是所有模型都必须遵守的数学定律。

### 21.4 Cosine Decay 余弦衰减

先单独看这个函数：

```java title="cs336/CosineDecay.java"
static double cosineDecay(double progress) {

    return 0.5 * (1.0 + Math.cos(Math.PI * progress));
}
```

`progress` 的定义域是 `[0, 1]`：

| Progress | 返回值 |
| --- | --- |
| 0.00 | 1.0000 |
| 0.25 | 0.8536 |
| 0.50 | 0.5000 |
| 0.75 | 0.1464 |
| 1.00 | 0.0000 |

它在两端变化缓慢、中间下降较快。

转成学习率：

```java
double learningRate(double progress, double peakLR, double minLR) {

    return minLR
            + (peakLR - minLR) * cosineDecay(progress);
}
```

训练结束时学习率不必降到零，可以留一个较小的值。

### 21.5 实现完整的 Scheduler

```java title="cs336/ScheduleConfig.java"
public record ScheduleConfig(
        long totalSteps,
        long warmupSteps,
        double peakLR,
        double minLR) {

    public ScheduleConfig {

        if (warmupSteps < 0 || warmupSteps >= totalSteps) {
            throw new IllegalArgumentException(
                    "warmupSteps 必须落在 [0, totalSteps)：" + warmupSteps);
        }

        if (minLR < 0.0 || minLR > peakLR) {
            throw new IllegalArgumentException(
                    "要求 0 ≤ minLR ≤ peakLR，实际 " + minLR + " / " + peakLR);
        }
    }
}
```

```java title="cs336/CosineScheduler.java"
public final class CosineScheduler implements LearningRateScheduler {

    private final ScheduleConfig config;

    public CosineScheduler(ScheduleConfig config) {
        this.config = config;
    }

    @Override
    public double get(long step) {

        if (step < 0) {
            throw new IllegalArgumentException("step 不能为负：" + step);
        }

        if (step < config.warmupSteps()) {
            return config.peakLR() * step / config.warmupSteps();
        }

        if (step >= config.totalSteps()) {
            return config.minLR();
        }

        double progress = (double) (step - config.warmupSteps())
                / (config.totalSteps() - config.warmupSteps());

        double coefficient = 0.5 * (1.0 + Math.cos(Math.PI * progress));

        return config.minLR()
                + (config.peakLR() - config.minLR()) * coefficient;
    }
}
```

配置校验现在由 `ScheduleConfig` 的构造器负责，Scheduler 只管算。

拿一组典型参数画出来（`totalSteps = 10000`、warmup = 1000、peak = 3e-4、min = 3e-5）：

```echarts title="Warmup 10% + Cosine Decay" note="纵轴单位是 1e-4。前 1000 步线性上升，之后按余弦降到峰值的十分之一。" height="320"
{
  "tooltip": {"trigger": "axis", "formatter": "{b} step：{c} × 1e-4"},
  "grid": {"left": 52, "right": 28, "top": 40, "bottom": 40},
  "xAxis": {"type": "category", "name": "step", "data": ["0", "500", "1000", "1500", "2000", "2500", "3000", "3500", "4000", "4500", "5000", "5500", "6000", "6500", "7000", "7500", "8000", "8500", "9000", "9500", "10000"]},
  "yAxis": {"type": "value", "name": "LR × 1e-4", "min": 0, "max": 3.2},
  "series": [
    {"name": "learning rate", "type": "line", "smooth": false, "showSymbol": false, "data": [0.0, 1.5, 3.0, 2.9795, 2.9186, 2.8191, 2.6842, 2.5178, 2.325, 2.1117, 1.8844, 1.65, 1.4156, 1.1883, 0.975, 0.7822, 0.6158, 0.4809, 0.3814, 0.3205, 0.3]}
  ]
}
```

这张图上有两个拐点：step 1000 是 warmup 的顶点，之后斜率由平变陡再由陡变平。

Scheduler 本质上只是一个确定性函数：

```text
long step -> double learningRate
```

它不需要读模型参数，也不需要读 Loss。也正因为如此，它是最容易被画出来、被复核的一块。

### 21.6 Gradient Clipping 梯度裁剪

假设训练中突然出现一个异常 Batch。

正常情况下 `gradient = 0.03`，某次反向传播之后 `gradient = 30000.0`。

即使 AdamW 有自适应机制，这种异常也会扰乱历史统计。

所以要在 Optimizer 之前加一个组件：

```java title="cs336/GradientClipper.java"
public interface GradientClipper {

    void clip(List<Parameter> parameters);
}
```

最直接的做法是逐元素截断：

```java
static double clip(double gradient, double limit) {

    return Math.max(-limit, Math.min(limit, gradient));
}
```

但它会改变方向：

```java
Vector gradient = Vector.of(3.0, 4.0);

// 逐元素裁剪，limit = 1.0
Vector clipped = Vector.of(1.0, 1.0);
```

原来是 `3:4`，现在变成 `1:1`。方向被改掉了。

### 21.7 Global Gradient Norm

我们希望限制整体长度，同时保留方向。

先要一个全局范数——把整个模型的梯度当成一个巨大的向量：

```java title="cs336/GradNorm.java"
static double globalGradNorm(List<Parameter> parameters) {

    double sum = 0.0;

    for (Parameter parameter : parameters) {

        Tensor grad = parameter.gradient();

        for (float value : grad.elements()) {
            sum += (double) value * value;
        }
    }

    return Math.sqrt(sum);
}
```

假设整个模型只有两个梯度：

```java
double[] gradients = {3.0, 4.0};

double globalNorm = 5.0;
double maxNorm = 1.0;
```

算一个统一的缩放系数：

```java
double scale = maxNorm / globalNorm;

// 0.2
```

再缩放所有梯度：

```java
gradients[0] *= scale; // 0.6
gradients[1] *= scale; // 0.8
```

```stats title="按范数缩放 [3.0, 4.0]" meta="maxNorm = 1.0" note="同一个系数乘到所有梯度上，方向保留、长度被压到阈值。"
## 裁剪前
梯度 | 3.0000, 4.0000 | 比例 3:4
长度 | 5.0000 | √(9 + 16)
## 裁剪后
缩放系数 | 0.2000 | 1.0 / 5.0
梯度 | 0.6000, 0.8000 | 比例仍是 3:4
长度 | 1.0000 | 正好等于阈值
```

完整实现：

```java title="cs336/ClipGradNorm.java"
static void clipGradNorm(List<Parameter> parameters, double maxNorm) {

    double norm = globalGradNorm(parameters);

    if (!Double.isFinite(norm)) {
        throw new ArithmeticException("Non-finite gradient");
    }

    if (norm <= maxNorm) {
        return;
    }

    double scale = maxNorm / norm;

    for (Parameter parameter : parameters) {
        parameter.gradient().multiplyInPlace(scale);
    }
}
```

注意范数不有限时直接抛异常，而不是缩放——NaN 乘任何数还是 NaN，缩下去只会把故障藏起来。

另外，裁剪限制的是进入 Optimizer 的原始梯度长度，并不保证 AdamW 最终的参数更新长度也小于这个阈值（第二条是自适应缩放说了算的）。

### 21.8 什么叫模型练炸了？

训练失败不是单一现象，值得拆成不同类型：

```java title="cs336/TrainingFailure.java"
public enum TrainingFailure {

    LOSS_SPIKE,

    GRADIENT_EXPLOSION,

    GRADIENT_VANISHING,

    NUMERICAL_OVERFLOW,

    DIVERGENCE,

    LEARNING_STAGNATION
}
```

| 故障 | 典型表现 |
| --- | --- |
| Loss Spike | Loss 突然升高 |
| Gradient Explosion | 梯度异常增大 |
| Gradient Vanishing | 梯度长期过小 |
| Numerical Overflow | 出现 Infinity 或 NaN |
| Divergence | Loss 持续恶化 |
| Learning Stagnation | Loss 长期不下降 |

最容易被误判的是 Loss Spike：

```echarts title="一次 Loss Spike 的形状" note="示意形状，不是任何一次真实运行的记录。尖峰之后如果回到原曲线，说明异常 batch 被稀释掉了。" height="300"
{
  "tooltip": {"trigger": "axis"},
  "grid": {"left": 52, "right": 28, "top": 36, "bottom": 40},
  "xAxis": {"type": "category", "name": "step", "data": ["0", "200", "400", "600", "800", "1000", "1200", "1400", "1600", "1800", "2000"]},
  "yAxis": {"type": "value", "name": "loss", "min": 2, "max": 10},
  "series": [
    {"name": "loss", "type": "line", "showSymbol": true, "symbolSize": 5, "data": [9.6, 8.4, 6.9, 5.6, 4.7, 4.1, 8.7, 4.2, 3.35, 3.1, 3.02]}
  ]
}
```

这些现象互相关联，但不等价：一次 Spike 不代表整个训练失败，而一个数值始终有限、曲线始终平滑的模型，也完全可能什么都没有学到。

### 21.9 Training Monitor

工程上不该只记录 Loss：

```java title="cs336/TrainingMetrics.java"
public record TrainingMetrics(

        long step,

        double trainingLoss,

        double validationLoss,

        double learningRate,

        double gradientNorm,

        double parameterNorm,

        double updateNorm) {
}
```

尤其值得盯的是参数的相对更新幅度：

```java
double relativeUpdate = updateNorm / Math.max(parameterNorm, 1e-12);
```

例如：

```java
parameterNorm = 100.0;
updateNorm = 0.01;

relativeUpdate = 0.0001;
```

这表示这次更新的向量长度约为参数向量的万分之一。

有了这一组指标，才能区分是优化器、梯度、数值精度，还是数据出了问题——只看 Loss 的话，六种故障里有四种长得一样。

### 21.10 更新训练循环

```java title="cs336/TrainLoop.java"
for (long step = 1; step <= totalSteps; step++) {

    optimizer.zeroGrad();

    TrainingBatch batch = dataLoader.next();

    BatchLogits logits = model.forward(batch.input());

    Loss loss = crossEntropy.forward(logits, batch.target());

    loss.backward();

    double gradNorm = globalGradNorm(model.parameters());

    clipGradNorm(model.parameters(), 1.0);

    double lr = scheduler.get(step);

    optimizer.step(lr);

    monitor.record(step, loss.value(), gradNorm, lr);
}
```

注意顺序：先测量范数（这时候梯度还是原始的），再裁剪，再取学习率，最后更新。

这里假设全精度计算、遇到非有限梯度就终止训练。真实系统还要处理混合精度、异常恢复和梯度累积。

### 21.11 一个新的问题

假设只有一张显存很小的 GPU：

```java
int desiredBatchSize = 64;

int maximumPhysicalBatchSize = 2;
```

我们希望每次 AdamW 更新用 64 条序列，但显存只允许一次处理 2 条。

必须换卡吗？

回忆自动微分里那行：

```java
parent.grad += current.grad * localDerivative;
```

梯度本身是可以累加的。所以可以这样：

```java
optimizer.zeroGrad();

for (int i = 0; i < 32; i++) {

    Loss loss = model.trainMicroBatch();

    loss.divide(32).backward();
}

optimizer.step();
```

一次只处理两条序列，累积 32 次梯度，最后只更新一次参数。

下一课：Gradient Accumulation（梯度累积）、Micro Batch 与 Effective Batch Size。

我们要研究如何在有限显存下训练更大的模型，并推导梯度累积在什么条件下与真正的大 Batch 训练数学等价——注意「除以 32」那一行，它并不是可选的。
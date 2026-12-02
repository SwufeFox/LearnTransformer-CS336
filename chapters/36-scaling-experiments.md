---
title: '别先开大炉，先用小实验画出曲线'
subtitle: 'IsoFLOP 实验、拟合与外推'
description: '构造固定预算的训练矩阵，拟合幂律并验证外推，将不确定性转化为下一轮实验决策。'
---

上一章给出了一个可计算的经验模型。现在的问题是：系数从哪里来？我们不能拿别人数据上的 Scaling Law 直接预测自己的模型。

## 36.1 先把实验定义成不可变对象

```java title="cs336/ScalingTrial.java"
public record TrialSpec(String id, DenseConfig model, long tokens,
    long seed, String tokenizerHash, String datasetHash,
    String recipeHash) {}
public record TrialResult(TrialSpec spec, double valNll,
    double modelFlops, long actualTokens, double wallSeconds,
    boolean completed) {}
```

比较时必须统一 tokenizer、数据分布、验证集、模型家族与训练目标。每次实验记录实际 Token 与计算量；训练中途 OOM 或发散不是一个合法的最终 Loss，但消耗的预算仍需记录。不能默默只保留最好的 seed。

## 36.2 IsoFLOP：在同一计算预算内比较规模

假设使用 C≈6ND 的近似口径，将预算分为三个量级。每个预算选择几个参数量不同的模型，再根据预算计算 D。

```java title="cs336/IsoFlopPlan.java"
record Candidate(long parameters,long tokens,double estimatedFlops) {}
List<Candidate> isoFlop(double budget,List<Long> modelSizes) {
    return modelSizes.stream().map(n -> {
        long d = (long)Math.floor(budget/(6.0*n));
        return new Candidate(n,d,6.0*n*d);
    }).toList();
}
```

```data title="示意实验网格（非实测）"
预算 FLOPs | 模型 M | Token M
6e15 | 10 | 100
6e15 | 20 | 50
6e15 | 40 | 25
2.4e16 | 20 | 200
2.4e16 | 40 | 100
2.4e16 | 80 | 50
9.6e16 | 40 | 400
9.6e16 | 80 | 200
9.6e16 | 160 | 100
```

每档至少应覆盖预计最优点的两侧。若最好的点始终位于搜索边缘，不能宣称已经找到最优，应该扩大该方向或重新设计网格。上表只是演示实验设计，不表示这些规模一定可在某种免费 GPU 上运行。

## 36.3 公平的训练配方

不同规模的最佳学习率、batch 和 warmup 可能不同。强行固定全部超参数可能让某一规模处于不合理状态；反过来为某组模型投入远更多调参预算也不公平。

```java
record Recipe(double peakLr,double minLr,double warmupFraction,
              long tokensPerUpdate,double weightDecay) {}
```

选择预先声明的统一调参规则或按规模的小网格；每条 run 使用与目标训练长度匹配的 schedule。不能把一个为 1B Token 设计的长 cosine schedule 的 10M Token checkpoint，直接视为专门针对 10M Token 预算训练的等价模型。

## 36.4 拟合的目标是什么？

对完成的 run，拟合第 35 章的经验式。把正系数使用 log 参数化，可以让优化器在无约束空间搜索而不产生负的 A、B、α、β。

```java title="cs336/FitObjective.java"
record RawLaw(double e,double logA,double logB,
              double logAlpha,double logBeta) {
    ScalingLaw decode() {
        return new ScalingLaw(e,Math.exp(logA),Math.exp(logB),
            Math.exp(logAlpha),Math.exp(logBeta));
    }
}
double objective(RawLaw raw,List<TrialResult> runs) {
    ScalingLaw law = raw.decode();
    double sum = 0;
    for (TrialResult run : runs) {
        double prediction = law.predict(run.spec().model().totalParams(),
                                       run.actualTokens());
        double err = prediction-run.valNll();
        sum += err*err;
    }
    return sum/runs.size();
}
```

约束 e 为合理非负范围，避免极端外推；优化可以使用数值梯度、L-BFGS 或其他非线性最小二乘求解器。N、D 的尺度巨大时建议在拟合前明确归一化单位。若噪声重尾，可比较 Huber loss 等稳健目标。

## 36.5 更容易实现的方法：拟合最优点

每个 IsoFLOP 档位画出 valLoss 对 log(N) 的曲线，在最小值附近用二次函数拟合。找到 Nopt 后，对不同预算的 log(Nopt) 与 log(C) 做线性回归。

```java
record OptimalPoint(double budget,double parameters,double loss) {}
record LogLinearFit(double intercept,double slope) {
    double predict(double budget) {
        return Math.exp(intercept+slope*Math.log(budget));
    }
}
```

Slope 就是预算规模的增长指数。少数点的二次拟合只适合局部；若曲率为负或顶点在观测区间外，就不应采信。可分离 Loss 模型与 IsoFLOP 最优点拟合是两个相关但不同的估计方法。

## 36.6 验证外推，而不是只报拟合误差

```java
List<TrialResult> train = lowerBudgetRuns();
List<TrialResult> holdout = highestBudgetRuns();
ScalingLaw law = fit(train);
PredictionError error = evaluate(law, holdout);
```

把高预算档位保留为外推验证，而不是随机拆散相邻 checkpoint。多个 checkpoint 同一 run 的误差相关，不能当作完全独立样本。可以按独立 run 或数据 seed bootstrap，重新拟合得到预测区间。外推越远，不确定性一般越大；不能用很高的训练 R² 掩盖域外失效。

## 36.7 一个可证伪的实验规则

```java
record DecisionRule(double maxHoldoutNllError,
                    double minImprovement, double maxBudget) {}
```

预注册判据：若保留预算上误差超过容忍阈值，停止盲目扩炉，检查 schedule、数据重复、架构变化与拟合函数。若预测的两种方案差异小于 seed 间波动，追加复现实验，而不是假装小数点后三位有决定性意义。

最终交付应包含原始 ledger、可复现配置、Loss 拟合、固定预算曲线、外推验证、下一轮候选及资源估算。CS336 Assignment 3 使用训练 API 查询结果进行 scaling 拟合；这里同样的实验协议也适用于自己的小模型。

下一卷：训练得到的是参数，部署还需要一套完全不同的执行系统。

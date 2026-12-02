---
title: '别先开大炉，先用小实验画出曲线'
subtitle: 'IsoFLOP 实验、拟合与外推'
description: '构造固定预算的训练实验矩阵，拟合幂律并做留一外推验证，把拟合的不确定性转化为下一轮实验的决策依据。'
---

上一章推导了一套可以计算的经验公式。但真要用到自己的项目里，紧接着的问题是：**公式里的五个常数从哪里来？**

既然 Scaling Law 的系数高度依赖具体语料、tokenizer 和训练配方，我们就不能把别人论文里的常数直接拿来预测自己的模型，而只能先花一小笔预算做小规模对照实验，自己把曲线画出来。

## 36.1 先把实验定义成不可变对象

做缩放实验最怕「跑完一轮发现对比条件没对齐」。动手之前，先把每次试验的输入规格和输出结果固定成不可变 `record`：

```java title="cs336/ScalingTrial.java"
public record TrialSpec(
        String id,
        DenseConfig model,
        long tokens,
        long seed,
        String tokenizerHash,
        String datasetHash,
        String recipeHash) {
}

public record TrialResult(
        TrialSpec spec,
        double valNll,
        double modelFlops,
        long actualTokens,
        double wallSeconds,
        boolean completed) {
}
```

把实验日志交给强类型管理后，几条实验纪律就很容易守住：

- 横向对比的所有试验，必须锁定相同的 `tokenizerHash`、数据分布（`datasetHash`）、验证集、模型家族和训练目标。
- 每次运行都要记录真实的 `actualTokens` 与 `modelFlops`。
- 如果某次训练中途 OOM 或 loss 发散（`completed == false`），它不能算作一个合法的最终验证损失，但烧掉的计算预算仍然必须记在账上；更不能事后悄悄删掉较差的随机种子，只保留最好看的那一次。

## 36.2 IsoFLOP：在同一计算预算内比较规模

有了实验记录，下一步是设计实验网格。如果大致采用 `C ≈ 6ND` 的口径，我们可以先选定几个跨度不同的总算力档位（例如 `6e15`、`2.4e16`、`9.6e16` FLOPs）；在每一档固定算力下，挑选几个参数量不同的模型，再反推出各自能训练多少 Token：

```java title="cs336/IsoFlopPlan.java"
record Candidate(long parameters, long tokens, double estimatedFlops) {
}

List<Candidate> isoFlop(double budget, List<Long> modelSizes) {
    return modelSizes.stream()
            .map(n -> {
                long d = (long) Math.floor(budget / (6.0 * n));
                return new Candidate(n, d, 6.0 * n * d);
            })
            .toList();
}
```

这就构成了一个典型的 IsoFLOP（「等算力」）实验矩阵：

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

设计网格时有一个关键原则：每一档预算下选的模型大小，都应该尽量把预期最优点包在中间。如果某档实验里验证损失最低的点总是落在最左边或最右边的边缘上，就不能宣称自己已经找到了最优点，而必须朝那个方向继续扩展搜索范围。

再次提醒，上表只是实验设计的示意，不代表这些规模一定能在某种免费 GPU 上顺利跑完。

## 36.3 公平的训练配方

跨规模比较时，超参数配方很容易成为隐藏的偏差来源。不同参数规模对应的最佳学习率、Batch 大小和 warmup 比例往往不同：强行把全部超参数锁死，可能让某几个规模处于明显次优的状态；反过来，只给其中某一组模型投入远超其他组的调参精力，同样不公平。

```java
record Recipe(
        double peakLr,
        double minLr,
        double warmupFraction,
        long tokensPerUpdate,
        double weightDecay) {
}
```

更稳妥的做法，是事先定好统一的调参规则（或者按规模设计小网格）。

尤其要注意学习率调度器的长度对齐：**每一条试验 run 必须使用与它自己的目标训练 Token 数相匹配的 schedule**。比如你正在跑一条 1B Token 的长 cosine 衰减曲线，走到 10M Token 时存下一个中间 checkpoint——此时的学习率几乎还没开始衰减，绝对不能把它当成「专门用 10M Token 预算训练出来的等价模型」拿去做拟合。

## 36.4 拟合的目标是什么？

收集到一批顺利完成的 `TrialResult` 之后，就可以拟合第 35 章的经验公式 `L(N, D)` 了。

直接优化原始系数很容易遇到 `A`、`B`、`α`、`β` 跑成负数的问题。一个很实用的技巧是在优化器里做对数参数化，让无约束优化器在实数域上自由搜索，再通过 `Math.exp(...)` 保证解码出的系数严格为正：

```java title="cs336/FitObjective.java"
record RawLaw(
        double e,
        double logA,
        double logB,
        double logAlpha,
        double logBeta) {

    ScalingLaw decode() {
        return new ScalingLaw(
                e,
                Math.exp(logA),
                Math.exp(logB),
                Math.exp(logAlpha),
                Math.exp(logBeta));
    }
}

double objective(RawLaw raw, List<TrialResult> runs) {
    ScalingLaw law = raw.decode();
    double sum = 0;

    for (TrialResult run : runs) {
        double prediction = law.predict(
                run.spec().model().totalParams(),
                run.actualTokens());
        double err = prediction - run.valNll();
        sum += err * err;
    }

    return sum / runs.size();
}
```

写拟合脚本时还有几个容易踩坑的数值细节：

- **限制渐近项 `e`**：把 `e` 约束在合理的非负区间内，避免外推时算出负的不可约损失。
- **单位归一化**：参数量 `N` 和 Token 数 `D` 动辄跨越好几个数量级，送进数值梯度、L-BFGS 或非线性最小二乘求解器之前，先对 `N`、`D` 做尺度归一化，能显著改善收敛性。
- **稳健损失**：如果个别实验受噪声影响呈现重尾误差，可以把均方误差换成 Huber loss 做一轮对比。

## 36.5 更容易实现的方法：拟合最优点

除了直接拟合五参数的二维损失曲面，还有一种实现起来更稳健的经典做法：在每一档 IsoFLOP 预算下，画出验证损失对 `log(N)` 的 U 形曲线，在谷底附近用二次多项式拟出该预算下的最优点 `Nopt`；收集齐几个预算档位的最优点后，再直接对 `log(Nopt)` 和 `log(C)` 做一元线性回归：

```java
record OptimalPoint(double budget, double parameters, double loss) {
}

record LogLinearFit(double intercept, double slope) {

    double predict(double budget) {
        return Math.exp(intercept + slope * Math.log(budget));
    }
}
```

这里的 `slope` 直接给出了最优模型规模随预算增长的幂律指数。

不过要注意它的适用边界：拿三五个点做二次曲线拟合只适合局部找谷底。如果拟出来的抛物线开口朝下（曲率为负），或者算出来的顶点跑出了实际观测的模型范围之外，这个 `Nopt` 就不能采信。此外也需分清，直接拟合可分离的 `L(N, D)` 模型与拟合 IsoFLOP 最优点曲线，是两种相关但并不完全等价的估计途径。

## 36.6 验证外推，而不是只报拟合误差

拟合出一条漂亮曲线并不难，难的是它往高算力外推时准不准。验证时不能只看训练点上的拟合残差，而应该把最高那一档预算保留下来当做外推测试集：

```java
List<TrialResult> train = lowerBudgetRuns();
List<TrialResult> holdout = highestBudgetRuns();

ScalingLaw law = fit(train);
PredictionError error = evaluate(law, holdout);
```

做留一外推验证时，切忌把同一条训练轨迹上的相邻 checkpoint 随机拆成训练集和验证集——同一条 run 上的多个 checkpoint 误差高度相关，根本不是独立样本。

如果想评估预测结果的不确定性，应当按**独立的 run** 或**数据随机种子**做 bootstrap 重采样、多次重新拟合来画出预测区间。外推跨越的量级越大，不确定性通常越高；决不能用很高的样本内 `R²` 来掩盖域外失效的风险。

## 36.7 一个可证伪的实验规则

在把真正的大炉点着之前，先预注册一套可证伪的决策判据：

```java
record DecisionRule(
        double maxHoldoutNllError,
        double minImprovement,
        double maxBudget) {
}
```

这套规则可以在关键时刻帮你省下大笔算力：

- 一旦在保留的高预算档位上，外推误差超过了 `maxHoldoutNllError`，就立刻停下盲目扩炉，回头排查 schedule 长度、数据重复、架构微调或拟合函数本身的问题。
- 如果模型预测出两种候选方案的损失差距，还没有同一配置换不同随机种子的波动大，就应该补跑复现实验，而不是假装小数点后第三位有什么决定性意义。

一套完整的 Scaling 实验交付，应当包含原始实验账本、可复现配置、Loss 拟合结果、固定预算曲线、外推验证误差、下一轮候选清单以及资源预算估算。在 CS336 Assignment 3 中，大家会利用训练 API 返回的结果完成 scaling 拟合；而这里整理出的整套实验协议，同样完全适用于自己训练小模型的工程实践。

下一卷：训练把参数定型了，但真正把模型部署上线去服务用户请求时，我们要面对的是一套截然不同的执行系统。

---
title: '优化策略时，别一次跳出旧策略的分布'
subtitle: 'Actor-Critic、GAE 与 PPO'
description: '从行为策略的概率比率推导 clipped surrogate，理解价值模型、优势与多轮更新的边界。'
---

上一章的 REINFORCE 每次采样一批样本，只敢更新一次参数。

但在大语言模型里，生成一整批长回答的开销极高。既然采样这么贵，我们自然希望同一批 Rollout 数据能反复利用，做多轮梯度优化。

问题随之而来：一旦新策略更新了几步、偏离了当初采样时的旧策略，原来的梯度估计就会失真。PPO（Proximal Policy Optimization）正是通过一个带截断的代理目标，把策略更新步子拴在安全范围内。

## 47.1 Actor、Critic 与 Reference 不是同一个对象

在实现 PPO 之前，先把参与训练的几个模型角色在类型上彻底拆开：

```java title="cs336/ActorCritic.java"
interface Actor {
    DifferentiableScalar logProb(State state, TokenId action);
}

interface Critic {
    DifferentiableScalar value(State state);
}

interface ReferencePolicy {
    double logProb(State state, TokenId action);
}

record State(Prompt prompt, Completion prefix) {
}
```

一次完整的 PPO 训练里，这四个角色各司其职：

- **Actor**：当前正在训练、需要更新权重的语言模型策略。
- **Critic**：用来估计从当前 `state` 出发还能拿到的期望回报，负责给 Actor 构造低方差的 `advantage`。
- **Reference**：冻结不动的参考策略，用来衡量并约束模型不要偏离初始分布太远。
- **Old Policy**：采集本批数据时保存下来的行为策略快照。

工程上，`Critic` 可以与 `Actor` 共享一部分 backbone 参数，也可以完全独立成两个网络——不同的选择会直接改变梯度耦合方式与显存分配。

## 47.2 Rollout 必须存下旧概率

要把同一批采样数据用于多轮优化，采集时就必须把每一步的旧对数概率和旧价值估计一起留档：

```java title="cs336/Transition.java"
record Transition(
        State state,
        TokenId action,
        double oldLogProb,
        double reward,
        double oldValue,
        boolean terminal) {
}

record Trajectory(List<Transition> steps, double bootstrapValue) {
}
```

这里有两条绝不能破的工程纪律：

- **冻结 `oldLogProb`**：在整个 PPO 更新周期内，`oldLogProb` 必须保持不变；每轮更新只是让新模型重新前向计算当前概率。如果不小心把 `oldLogProb` 也更新成了当前模型的输出，新旧概率比就会永远贴近 `1`，PPO 的约束也就形同虚设。
- **对齐采样分布**：生成阶段一旦使用了 `temperature`、`top-k` 或 `top-p`，实际行为分布就已经被改变。训练时的概率计算必须与真实采样策略及算法定义一致，不能不加说明地拿原始 logits 的对数概率去替代截断后的采样分布。

## 47.3 Importance Ratio

有了新旧两份对数概率，就能算出新策略相对于行为策略的概率比率：

```java
double ratio = Math.exp(newLogProb - oldLogProb);
```

这个比率背后的数学直觉来自重要性采样（Importance Sampling）。

在同一个 `state` 下，设旧策略为 `q`、新策略为 `p`，只要 `p` 的支撑集包含在 `q` 的支撑集内（即所有 `p > 0` 的动作都满足 `q > 0`），期望 `E_q[(p / q) * f(action)]` 就等于 `E_p[f(action)]`。

不过要看清它的近似边界：PPO 的逐步代理目标仍然只评估「旧策略曾经访问过的 `state` 分布」，因此它并不是严格意义上的全轨迹 off-policy 校正。

## 47.4 Clipped Surrogate Objective

有了优势 `A` 和概率比率 `r`，PPO 不直接最大化 `r * A`，而是最大化 `r * A` 与 `clip(r, 1 - eps, 1 + eps) * A` 中较小的那一个：

```java title="cs336/PpoObjective.java"
static double clip(double x, double low, double high) {
    return Math.max(low, Math.min(high, x));
}

static double policyLoss(
        double newLogP,
        double oldLogP,
        double advantage,
        double epsilon) {
    double ratio = Math.exp(newLogP - oldLogP);
    double plain = ratio * advantage;
    double clipped = clip(ratio, 1 - epsilon, 1 + epsilon) * advantage;
    return -Math.min(plain, clipped);
}
```

把 `epsilon = 0.2`、优势分别为 `+1` 和 `-1` 时的最大化目标摆出来看，就能明白为什么要取 `min`：

```data title="epsilon=0.2 时的最大化目标"
ratio | A=+1 | A=-1
0.5 | 0.5 | -0.8
0.8 | 0.8 | -0.8
1.0 | 1.0 | -1.0
1.2 | 1.2 | -1.2
1.5 | 1.2 | -1.5
```

这张表里藏着两个不对称的保护机制：

- 当 `A = +1`（这个动作比预期更好）且 `r > 1.2` 时，收益被封顶在 `1.2`，阻止策略因为一次好结果就把概率拉爆；但如果 `r < 0.8`（朝错方向跑了），`plain` 会保留完整的上升梯度把它拉回来。
- 当 `A = -1`（这个动作比预期更差）且 `r < 0.8` 时，继续压低概率不会再带来额外收益；但如果 `r = 1.5`（非但没降反而升高了），`min(-1.5, -1.2)` 会挑出更痛的 `-1.5`。千万不能写成「先对 `ratio` 做 `clip`，再直接乘 `advantage`」，那样会丢掉朝错误方向更新时的惩罚。

还要提醒一点：`clip` 并不是硬性的 KL 上界，也不能保证更新之后每个动作的概率比都乖乖落在区间里。因为参数共享以及其他样本的梯度同样会影响同一个 `state`，训练时依然要监控实际的 KL 与 clip fraction。

## 47.5 Critic 与 Return

`Critic` 的任务是预测从当前 `state` 出发的未来总回报。如果奖励只在整段 `completion` 结束时给一次，那么中间每一步的外部奖励都可以设为 `0`——或者在中间步骤加入定义明确的逐 Token KL 惩罚。

```java
double target = observedReturn;
Loss valueLoss = squaredError(critic.value(state), target);
```

但如果序列很长，直接拿整条轨迹的观测回报去回归，`return` 的方差会非常大。于是实战中通常用 GAE（Generalized Advantage Estimation），把一阶 TD 残差按折扣系数累计起来构造更平稳的优势估计。

## 47.6 GAE 的逆序循环

因为每一步的优势都依赖未来步骤的价值估计，GAE 从轨迹的最后一步倒着往前扫一遍：

```java title="cs336/Gae.java"
record AdvantageTarget(double advantage, double valueTarget) {
}

static AdvantageTarget[] gae(Trajectory trajectory, double gamma, double lambda) {
    var steps = trajectory.steps();
    var result = new AdvantageTarget[steps.size()];
    double nextValue = trajectory.bootstrapValue();
    double nextAdv = 0;

    for (int t = steps.size() - 1; t >= 0; t--) {
        Transition s = steps.get(t);
        double notDone = s.terminal() ? 0.0 : 1.0;
        double delta = s.reward() + gamma * notDone * nextValue - s.oldValue();
        double adv = delta + gamma * lambda * notDone * nextAdv;
        result[t] = new AdvantageTarget(adv, adv + s.oldValue());
        nextAdv = adv;
        nextValue = s.oldValue();
    }

    return result;
}
```

写这段逆序循环时，最容易出偏差的是终止标记 `terminal`：

- 如果 episode 是**真正结束**（模型吐出 `EOS` 或完成任务），`notDone` 为 `0`，不再引入后续 bootstrap 价值。
- 如果只是达到了最大生成长度而被**强制截断**、任务本身尚未结束，则应当把对应下一状态的 `value` 接上来做 bootstrap。把截断当成终止会系统性地压低长回答的价值估计。

许多语言推理任务会取 `gamma = 1`，把调节方差与偏差的旋钮交给 `lambda`。而在接下来的 PPO 优化阶段，`valueTarget` 与 `advantage` 都要当作冻结常量使用，不能再参与梯度回传。

## 47.7 完整 PPO 更新周期

把 Rollout 采样、GAE 优势计算和多轮小批量更新串起来，就是完整的 PPO 训练外环：

```java
List<Trajectory> rollouts = collector.sample(oldActor, promptBatch);
List<TrainingTransition> dataset = computeAdvantages(rollouts, oldCritic);

for (int epoch = 0; epoch < ppoEpochs; epoch++) {
    for (var batch : shuffleAndBatch(dataset)) {
        optimizer.zeroGrad();
        Loss actorLoss = clippedPolicyLoss(actor, batch);
        Loss criticLoss = regressionLoss(critic, batch);
        Loss entropyBonus = policyEntropy(actor, batch);
        Loss total = actorLoss.add(criticLoss.multiply(valueCoef))
                .subtract(entropyBonus.multiply(entropyCoef));
        total.backward();
        clipGradNorm(trainableParameters, 1.0);
        optimizer.step(lr);
    }
    if (measuredOldPolicyKl() > klStopThreshold) {
        break;
    }
}
```

落地到真实训练框架时，有四处细节不能含糊：

- 可以为 `Actor` 和 `Critic` 配独立优化器，也可以在共享参数时显式控制更新规则。
- Padding、原始 `prompt` Token 以及 `EOS` 之后的无效位置，必须从 `policyLoss` 中屏蔽掉。
- 参考模型的 KL 约束既可以扣在 rollout 的每步 `reward` 里，也可以直接写成独立损失项——但绝不能两边同时算，否则就重复计入了。
- Token 级还是 Sequence 级的损失归一化口径，必须在整个训练脚本里保持一致。

## 47.8 为什么 LLM 的 PPO 很贵？

在大语言模型上跑标准 PPO，系统负担非常重：你往往要同时伺候 Actor 训练、Old Policy 采样、Reference 算对数概率、Reward Model 打分以及 Critic 估值，而且自回归生成轨迹本身还是串行过程。

工程上常见优化包括：预先缓存旧策略与参考模型的 log-prob、让冻结模型只走纯推理引擎，或者分时复用显存——但无论怎么腾挪，都不能破坏策略版本的对应关系。

监控看板上也不应该只有一条上升的 reward 曲线。请同时盯住真实任务通过率、KL 散度、策略熵（entropy）、clip fraction、value error、优势分布、回答长度与采样吞吐；一旦出现「奖励一路走高，真实任务指标却往下掉」，说明策略已经跑偏，绝不能宣称对齐成功。

参考 [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438)。

下一章：既然 PPO 系统这么重，如果我们手里已经攒了一批成对偏好数据，能不能绕过显式 Reward Model 和在线采样，直接拿偏好数据更新语言模型？

---
title: '优化策略时，别一次跳出旧策略的分布'
subtitle: 'Actor-Critic、GAE 与 PPO'
description: '从行为策略的概率比率推导 clipped surrogate，理解价值模型、优势和多轮更新的边界。'
---

REINFORCE 直接使用当前策略采样和更新。生成一批长回答成本很高，能否让同一批数据被用于多次优化？随着新策略偏离采样策略，原来的梯度估计会失真。PPO 通过受约束的代理目标限制更新。

## 47.1 Actor、Critic 与 Reference 不是同一个对象

```java title="cs336/ActorCritic.java"
interface Actor { DifferentiableScalar logProb(State state,TokenId action); }
interface Critic { DifferentiableScalar value(State state); }
interface ReferencePolicy { double logProb(State state,TokenId action); }
record State(Prompt prompt,Completion prefix) {}
```

Actor 是要训练的语言模型。Critic 估计当前 state 之后能够取得的期望回报，用于构造 advantage。Reference 是固定参考策略，用于约束远离原有模型的程度。Old Policy 则是采集当前 rollout 时的行为策略快照。Critic 可以与 Actor 共享部分 backbone，也可以独立；这会改变梯度与资源分配。

## 47.2 Rollout 必须存下旧概率

```java title="cs336/Transition.java"
record Transition(State state,TokenId action,double oldLogProb,
    double reward,double oldValue,boolean terminal) {}
record Trajectory(List<Transition> steps,double bootstrapValue) {}
```

Old log probability 在整个 PPO 更新周期固定不变。新模型每轮重新 forward，得到当前 log probability。若把 oldLogProb 也更新成当前模型值，比率永远接近 1，算法失去其预期约束。

生成时使用 temperature、top-k 或 top-p 会改变行为分布。训练概率必须与实际采样策略及算法定义一致，不能不加说明地用原始 logits 的 log probability 代替截断采样分布。

## 47.3 Importance Ratio

```java
double ratio = Math.exp(newLogProb-oldLogProb);
```

这是当前策略对 sampled action 的概率与行为策略概率之比。在同一 state 下，若 q 为旧策略、p 为新策略，且 p 的支持集包含在 q 的支持集内（即所有 p>0 的 action 都满足 q>0），期望 `E_q[(p/q)*f(action)]` 等于 `E_p[f(action)]`。PPO 的逐步代理目标仍固定使用旧策略访问的 state 分布，因此不是精确的全轨迹 off-policy 校正。

## 47.4 Clipped Surrogate Objective

PPO 使用 advantage A 和比率 r。最大化以下两个值的较小者：`r*A` 与 `clip(r,1-eps,1+eps)*A`。

```java title="cs336/PpoObjective.java"
static double clip(double x,double low,double high) {
    return Math.max(low,Math.min(high,x));
}
static double policyLoss(double newLogP,double oldLogP,double advantage,
                         double epsilon) {
    double ratio = Math.exp(newLogP-oldLogP);
    double plain = ratio*advantage;
    double clipped = clip(ratio,1-epsilon,1+epsilon)*advantage;
    return -Math.min(plain,clipped);
}
```

对 A=+1，r 大于 1.2 后，奖励提高 action 概率的收益被截断。对 A=-1，r 小于 0.8 后，继续降低 action 概率不再获得额外代理收益。不能仅对 ratio 做 clip 再乘 advantage，因为那样会失去对朝错误方向更新的惩罚。

```data title="epsilon=0.2 时的最大化目标"
ratio | A=+1 | A=-1
0.5 | 0.5 | -0.8
0.8 | 0.8 | -0.8
1.0 | 1.0 | -1.0
1.2 | 1.2 | -1.2
1.5 | 1.2 | -1.5
```

PPO clip 不是硬性 KL 上界，也不能保证更新后的每个 action 概率都在区间内。参数共享及其他样本会影响同一 state，仍需监控实际 KL 与 clip fraction。

## 47.5 Critic 与 Return

Critic 希望预测从当前 state 起的未来总奖励。若只在 completion 最后给一个 reward，可以将中间 reward 设为零，或者加入定义明确的逐 Token KL 惩罚。

```java
double target = observedReturn;
Loss valueLoss = squaredError(critic.value(state),target);
```

长序列任务的 return 可能噪声很大。Generalized Advantage Estimation（GAE）使用一阶 TD residual 和折扣累积构造优势。

## 47.6 GAE 的逆序循环

```java title="cs336/Gae.java"
record AdvantageTarget(double advantage,double valueTarget) {}
static AdvantageTarget[] gae(Trajectory trajectory,double gamma,double lambda) {
    var steps=trajectory.steps();
    var result=new AdvantageTarget[steps.size()];
    double nextValue=trajectory.bootstrapValue();
    double nextAdv=0;
    for (int t=steps.size()-1;t>=0;t--) {
        Transition s=steps.get(t);
        double notDone=s.terminal()?0.0:1.0;
        double delta=s.reward()+gamma*notDone*nextValue-s.oldValue();
        double adv=delta+gamma*lambda*notDone*nextAdv;
        result[t]=new AdvantageTarget(adv,adv+s.oldValue());
        nextAdv=adv;
        nextValue=s.oldValue();
    }
    return result;
}
```

如果真实 episode 结束（EOS 或任务终止），bootstrap 乘零；若只是采样长度截断且任务定义尚未终止，可使用对应下一 state 的 value。两者混淆会造成价值估计偏差。许多语言推理任务取 gamma=1，lambda 仍可调。ValueTarget 与 advantage 在更新期间视为常量。

## 47.7 完整 PPO 更新周期

```java
List<Trajectory> rollouts=collector.sample(oldActor,promptBatch);
List<TrainingTransition> dataset=computeAdvantages(rollouts,oldCritic);
for (int epoch=0;epoch<ppoEpochs;epoch++) {
    for (var batch : shuffleAndBatch(dataset)) {
        optimizer.zeroGrad();
        Loss actorLoss=clippedPolicyLoss(actor,batch);
        Loss criticLoss=regressionLoss(critic,batch);
        Loss entropyBonus=policyEntropy(actor,batch);
        Loss total=actorLoss.add(criticLoss.multiply(valueCoef))
            .subtract(entropyBonus.multiply(entropyCoef));
        total.backward();
        clipGradNorm(trainableParameters,1.0);
        optimizer.step(lr);
    }
    if (measuredOldPolicyKl()>klStopThreshold) break;
}
```

真实框架可以使用独立 optimizer 或共享参数的明确处理。Padding、prompt token、EOS 之后的无效位置不计 policy loss。参考模型 KL 可以放入 rollout reward 或明确加为独立损失，不能不小心重复计入。损失的 token/sequence 归一化口径也需要一致。

## 47.8 为什么 LLM 的 PPO 很贵？

要同时处理 Actor 训练、Old Policy rollout、Reference log-prob、Reward Model 和 Critic，且生成轨迹是串行的。可以缓存旧 log-prob、让固定模型只推理或分时驻留，但不能因此破坏策略版本的正确性。

监控实际 reward、任务通过率、KL、entropy、clip fraction、value error、优势分布、回答长度与采样吞吐。奖励升高而真实任务下降时，不能宣称对齐成功。

参考 [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438)。下一章：如果已经有偏好对，是否一定要训练一个 Reward Model，再进行在线 RL？

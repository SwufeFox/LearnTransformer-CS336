---
title: '让小模型猜，大模型批量验算'
subtitle: 'Speculative Decoding 与无偏接受采样'
description: '从贪心校验推广到严格保持目标分布的拒绝采样，推导分布无偏性、期望加速比与 KV Cache 回滚约束。'
---

自回归生成的本质是串行的：每吐出一个新 Token，模型就得把所有层完整走一遍。第 38 章已经看到，低并发时 Decode 阶段严重受限于权重读取带宽——算 1 个 Token 要把 2 GB 权重读一遍，一口气并行算 5 个 Token，读权重的总字节数几乎一模一样。

**Speculative Decoding（投机解码）** 正是抓住了这个不对称性：既然大模型「多算几个位置的验证」几乎不比「只算一个位置」更慢，那就先让一个轻量级的小模型（Draft）连续猜出几个候选 Token，再交给大模型（Target）在一次前向里批量验算。

## 40.1 两个模型的职责

先把草稿模型和目标模型的交互边界定下来：

```java title="cs336/Speculation.java"
record Proposal(TokenId token, ProbabilityDistribution draftDistribution) {
}

interface DraftModel {
    List<Proposal> propose(TokenSequence context, int count);
}

interface TargetModel {
    List<ProbabilityDistribution> verify(
            TokenSequence context,
            List<TokenId> proposed);
}
```

这里有三个必须对准的契约细节：

- `DraftModel.propose` 除了返回猜出来的 `TokenId`，还必须把当时采样所用的完整分布 `draftDistribution` 一并交出来——后面做无偏概率校验时要用。
- `TargetModel.verify` 通过一次带因果掩码的前向计算，同时给出每个草稿位置在对应前缀下的条件分布，外加「如果草稿全部通过，紧接着该怎么生成再下一个 Token」的额外分布。因此输入 `k` 个草稿 Token，返回列表的长度必须是 `k + 1`。
- **位置偏移与词表必须严格一致**：本章假设 Draft 与 Target 共用同一套 Tokenizer，拥有完全相同的 `TokenId` 语义；如果两者词表不同，需要专门的跨词表对齐机制。

## 40.2 Greedy 的简单版本

先看最直观的贪心解码（`argmax`）场景。假设 Draft 连续猜了 `A`、`B`、`C` 三个 Token，Target 一次性验证完这三个位置后，给出的 `argmax` 依次是 `A`、`B`、`D`。

前两个猜中了，直接放行；第三个位置 Target 认为应该是 `D` 而不是 `C`，于是拒绝 `C`、改输出 `D`，并把 `C` 之后残余的草稿全部作废：

```java
for (int i = 0; i < proposed.size(); i++) {
    TokenId correct = targetDistributions.get(i).argmax();
    if (!correct.equals(proposed.get(i).token())) {
        emit(correct);
        break;
    }
    emit(correct);
}
```

如果 `proposed` 里的全部草稿都被接受了，循环之外还能顺手把 `targetDistributions` 多出来的第 `k + 1` 个分布拿来做一次 `argmax`，白赚一个额外 Token。

在贪心策略下，只要忽略浮点计算差异和并列最大值的 tie-breaking 规则，这种批量校验的输出结果与 Target 一步步慢跑完全一致。但如果是带有温度、需要随机抽样的生成任务，就不能简单要求 `sampled == argmax`——那样会把随机性抹杀掉，破坏原本的输出分布。

## 40.3 保持目标随机分布

如何在「小模型先抽样、大模型再校验」的同时，保证最终生成出来的 Token 分布**严格等于** Target 自己的分布 `p`？答案是把拒绝采样（Rejection Sampling）和残余修正结合起来。

假设在同一个前缀下，Draft 的分布是 `q`，Target 的分布是 `p`。Draft 先从 `q` 中抽出了候选 `x`：

- 如果 `p(x) >= q(x)`，说明大模型比小模型更青睐 `x`，以概率 `1` 直接接受 `x`。
- 如果 `p(x) < q(x)`，说明小模型把 `x` 猜得过于频繁了，只能以 `p(x) / q(x)` 的概率接受它，把多余的概率质量退回去。

把这条接受判据写成函数：

```java title="cs336/AcceptReject.java"
boolean accept(
        TokenId x,
        ProbabilityDistribution p,
        ProbabilityDistribution q,
        RandomGenerator rng) {
    double proposal = q.probabilityOf(x);
    if (proposal <= 0) {
        throw new IllegalArgumentException();
    }
    return rng.nextDouble() < Math.min(1.0, p.probabilityOf(x) / proposal);
}
```

如果候选 `x` 被拒绝了，千万不能直接回过头从 `p` 里重新抽一个——那样会让那些本就容易被 `q` 猜中的 Token 占两次便宜，彻底偏离 `p`。

正确的做法是只从「大模型比小模型多出来的那部分概率质量」里重新采样，即构造归一化残余分布 `r(x) ∝ max(0, p(x) - q(x))`：

```java
double[] residual(double[] p, double[] q) {
    double[] r = new double[p.length];
    double total = 0;
    for (int i = 0; i < p.length; i++) {
        r[i] = Math.max(0, p[i] - q[i]);
        total += r[i];
    }
    if (total <= 0) {
        throw new IllegalStateException("no rejection mass");
    }
    for (int i = 0; i < r.length; i++) {
        r[i] /= total;
    }
    return r;
}
```

这段实现假设 `p` 和 `q` 都是合法的概率分布，且与前置采样完全一致。实际工程中，若浮点舍入误差导致极少数情况下残余总质量 `total` 逼近零，需要额外做好数值兜底保护。

## 40.4 为什么这确实输出 p？

这套两阶段规则之所以能做到严格无偏，代数推导其实只有三行。对词表里的任意一个 Token `x`：

1. **接受路径**：Draft 抽出 `x` 的概率是 `q(x)`，随后通过 `accept` 的概率是 `min(1, p(x) / q(x))`，两者相乘正好等于 `min(q(x), p(x))`。
2. **总拒绝概率**：所有 Token 的接受概率之和是 `sum(min(p, q))`，因此触发拒绝分支的总概率为 `1 - sum(min(p, q))`，它恰好等于所有正差值之和 `sum(max(0, p - q))`。
3. **拒绝路径**：一旦进入拒绝分支，归一化残余分布 `residual` 的分母恰好就是 `sum(max(0, p - q))`，与总拒绝概率正好消掉——于是拒绝路径最终把 `x` 选中的概率贡献刚好是 `max(0, p(x) - q(x))`。

把两条互不相交的路径相加：`min(q(x), p(x)) + max(0, p(x) - q(x)) = p(x)`。

```data title="双 Token 分布的接受与修正"
Token | p | q | 接受路径质量 | 拒绝路径质量 | 输出质量
A | 0.7 | 0.4 | 0.4 | 0.3 | 0.7
B | 0.3 | 0.6 | 0.3 | 0.0 | 0.3
```

上面证明的是单个位置上的精确等价。只要在每个位置都传入基于当前前缀的条件分布，并且在遇到第一个拒绝时立刻修正并终止本轮草稿，整条自回归序列的联合分布就依然与独立运行的 Target 模型完全相同。

## 40.5 一次完整的 speculative step

把提出草稿、批量校验、接受循环、拒绝修正以及全通过后的额外采样串成完整的一步：

```java
List<Proposal> draft = draftModel.propose(context, k);
List<ProbabilityDistribution> target = targetModel.verify(
        context,
        draft.stream().map(Proposal::token).toList());

for (int i = 0; i < draft.size(); i++) {
    Proposal candidate = draft.get(i);
    ProbabilityDistribution p = target.get(i);
    if (accept(candidate.token(), p, candidate.draftDistribution(), rng)) {
        emit(candidate.token());
        if (candidate.token().equals(eos)) {
            return;
        }
    } else {
        emit(sampleResidual(p, candidate.draftDistribution(), rng));
        return;
    }
}
emit(target.get(draft.size()).sample());
```

实现这一步时最容易踩两个坑：

- `verify` 必须返回 `k + 1` 个分布，最后一个 `target.get(draft.size())` 是草稿全部命中后用来采「bonus Token」的，绝不能漏算。
- 如果启用了 `temperature`、`topK` 或 `topP`，这些变换**必须先作用在 `p` 和 `q` 上**，再拿变换后的分布去算接受率和残余分布——绝不能拿过滤后的样本去对齐过滤前的原始分布。

## 40.6 接受率如何决定收益？

为了估计每次验证能换回多少个有效 Token，不妨做一个理想化假设：各位置的接受事件相互独立、接受率恒为 `a`，且暂不考虑碰到 EOS 提前结束的情况。

那么 `k` 个草稿里被接受的期望 Token 数是 `a + a² + … + a^k`，再加上最后必然产生 1 个纠正 Token 或 bonus Token：

```java
double expectedTokens(int k, double a) {
    double result = 1;
    for (int i = 1; i <= k; i++) {
        result += Math.pow(a, i);
    }
    return result;
}
```

```data title="k=4 的假设每次校验输出 Token 数" bars="期望 Token"
接受率 | 期望 Token
0.2 | 1.2496
0.5 | 1.9375
0.8 | 3.3616
1.0 | 5.0
```

不过真实生成里，前后位置的接受率并不独立——前面刚猜偏一点，后面的语境往往跟着一起偏。更重要的是，期望 Token 变多不等于端到端一定变快。加速能够成立，必须满足：

- `k` 步串行 Draft 推理的耗时，加上 1 次批量 Target 验证的耗时，必须明显低于老老实实逐 Token 跑 Target 生成相同数量 Token 的耗时。

如果 Draft 猜得太差（接受率低）、Target 验证本身很重，或者服务端正处于高 Batch 并发、GPU 算力已经吃满的状态（不再受限于权重带宽），投机解码的额外计算反而可能拖慢系统。

## 40.7 Cache 回滚是正确性的一部分

有状态增量推理下，光写对概率采样还不够，KV Cache 的长度管理同样决定了模型输出对不对：

```java
interface RewindableKvCache {
    int length();

    void truncate(int validLength);
}
```

在 `verify` 过程中，Target 往往已经把整个长度为 `k` 的草稿全写进了 KV Cache。如果第 `i` 个候选被拒绝了：

- 第 `i` 个及之后所有草稿位置写入的 KV 都已经失效，必须立刻 `truncate` 回退到已接受的前缀长度；
- 拒绝分支采样出来的那个纠正 Token，当时并没有真正作为输入走过 Target 前向，它的 KV 要留到下一轮调用时才能补写进去；
- Draft 和 Target 各自的 Cache 长度必须同步截断对齐，绝对不能让被拒绝的「平行宇宙历史」残留在下一轮的上下文中。

参考 [Speculative Decoding](https://arxiv.org/abs/2211.17192)。本章重点梳理了概率无偏性规则和核心伪代码；真正上线部署时，还需要把变长校验、连续批处理和分页缓存回滚融合进同一个调度循环。

下一卷：到这里，模型的计算架构、分布式训练、Scaling Laws 与推理系统已经全部拼齐。但决定模型最终能力上限的，往往不只是算力与架构，还有喂给它的数据。让我们从构建训练数据的第一道大门——Tokenizer 的完整算法——重新出发。

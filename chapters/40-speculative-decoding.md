---
title: '让小模型猜，大模型批量验算'
subtitle: 'Speculative Decoding 与无偏接受采样'
description: '从贪心校验推广到保持目标分布的拒绝采样，分析正确性、接受率与缓存回滚。'
---

自回归生成逐 Token 串行。即使 GPU 很快，每一步也要重新走过全部层。Speculative Decoding 尝试使用廉价 Draft 模型提前提出多个 Token，再由 Target 模型批量验证。

## 40.1 两个模型的职责

```java title="cs336/Speculation.java"
record Proposal(TokenId token,ProbabilityDistribution draftDistribution) {}
interface DraftModel {
    List<Proposal> propose(TokenSequence context,int count);
}
interface TargetModel {
    List<ProbabilityDistribution> verify(TokenSequence context,
                                         List<TokenId> proposed);
}
```

Target 通过一次 causal forward 为草稿的每个位置给出基于对应前缀的条件分布。必须确认这些分布的位置偏移正确，并额外取得草稿全部接受之后的下一 Token 分布。

Draft 与 Target 需要共享 Token ID 语义（本章假设相同 tokenizer）；不同 tokenizer 的 speculative 方法需要专门处理对齐。

## 40.2 Greedy 的简单版本

假设 Target 的输出策略是 argmax。Draft 连续猜了 A、B、C。Target 一次验证得到 A、B、D，那么接受 A、B，拒绝 C，输出 D 并丢弃不再有效的后续草稿。

```java
for (int i=0;i<proposed.size();i++) {
    TokenId correct = targetDistributions.get(i).argmax();
    if (!correct.equals(proposed.get(i).token())) {
        emit(correct);
        break;
    }
    emit(correct);
}
```

全接受时还可使用额外的 Target 分布生成一个 Token。它与逐步 greedy Target 等价（忽略浮点差异和并列 argmax 规则）。但随机采样不能简单照搬这个规则。

## 40.3 保持目标随机分布

假设 Draft 分布 q、Target 分布 p，在同一个前缀上先采样 x~q。接受概率为 min(1,p(x)/q(x))。

```java title="cs336/AcceptReject.java"
boolean accept(TokenId x,ProbabilityDistribution p,
               ProbabilityDistribution q,RandomGenerator rng) {
    double proposal = q.probabilityOf(x);
    if (proposal<=0) throw new IllegalArgumentException();
    return rng.nextDouble()<Math.min(1.0,p.probabilityOf(x)/proposal);
}
```

如果拒绝，就从残余分布 r(x) ∝ max(0,p(x)-q(x)) 采样。这不是直接再从 p 采一次，否则会改变总输出分布。

```java
double[] residual(double[] p,double[] q) {
    double[] r = new double[p.length];
    double total = 0;
    for (int i=0;i<p.length;i++) {
        r[i] = Math.max(0,p[i]-q[i]); total += r[i];
    }
    if (total<=0) throw new IllegalStateException("no rejection mass");
    for (int i=0;i<r.length;i++) r[i]/=total;
    return r;
}
```

假设 p、q 为有效概率分布且采样操作与它们一致。如果数值误差导致残余质量近零，需要专门的稳定策略。

## 40.4 为什么这确实输出 p？

Draft 提出 x 并被接受的概率为 q(x)×min(1,p(x)/q(x)) = min(q(x),p(x))。总拒绝概率为 1-sum(min(p,q))，恰好等于 sum(max(0,p-q))。拒绝后使用归一化的 residual，于是被拒绝分支贡献 max(0,p(x)-q(x))。

两条路径相加：min(q,p)+max(0,p-q)=p。这个证明针对单位置；在各位置使用正确的条件分布，并于首个拒绝处终止整段，就能扩展到自回归序列。

```data title="双 Token 分布的接受与修正"
Token | p | q | 接受路径质量 | 拒绝路径质量 | 输出质量
A | 0.7 | 0.4 | 0.4 | 0.3 | 0.7
B | 0.3 | 0.6 | 0.3 | 0.0 | 0.3
```

## 40.5 一次完整的 speculative step

```java
List<Proposal> draft = draftModel.propose(context,k);
List<ProbabilityDistribution> target = targetModel.verify(context,
    draft.stream().map(Proposal::token).toList());

for (int i=0;i<draft.size();i++) {
    Proposal candidate = draft.get(i);
    ProbabilityDistribution p = target.get(i);
    if (accept(candidate.token(),p,candidate.draftDistribution(),rng)) {
        emit(candidate.token());
        if (candidate.token().equals(eos)) return;
    } else {
        emit(sampleResidual(p,candidate.draftDistribution(),rng));
        return;
    }
}
emit(target.get(draft.size()).sample());
```

这里的 verify 约定返回 k+1 个分布。Temperature、top-p 等操作必须体现在实际使用的 p 与 q 中；不能用过滤前的 q 来校验过滤后抽出的 Token。

## 40.6 接受率如何决定收益？

假设各位置独立、接受率恒为 a，忽略 EOS。k 个草稿被接受的期望数量是 a+a²+…+a^k；每次校验还额外生成一个纠正或 bonus Token。

```java
double expectedTokens(int k,double a) {
    double result=1;
    for (int i=1;i<=k;i++) result+=Math.pow(a,i);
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

真实接受事件并不独立。加速成立要求 Draft 的串行成本加 Target 的批量验证成本低于逐 Token Target 的成本。若 Draft 质量太差、Target 验证过贵或高 batch 已经充分利用设备，可能反而变慢。

## 40.7 Cache 回滚是正确性的一部分

```java
interface RewindableKvCache {
    int length();
    void truncate(int validLength);
}
```

验证时可能为整个草稿建立了 KV。若第 i 个被拒绝，只保留到已接受前缀，修正 Token 在下一次需要实际 forward 才能写入正确 KV。Draft 和 Target 各自的 cache 都要同步截断，不能让拒绝的历史残留。

参考 [Speculative Decoding](https://arxiv.org/abs/2211.17192)。本章给出正确的概率规则和伪代码；实际服务需要融合验证、批处理和缓存管理。

下一卷：模型计算架构已经完整，但训练数据质量会直接限制最终能力。从 Tokenizer 的完整算法开始。

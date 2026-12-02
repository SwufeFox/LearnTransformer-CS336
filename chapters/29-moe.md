---
title: '模型拥有的参数，不等于一次计算的参数'
subtitle: 'Mixture of Experts 与稀疏路由'
description: '从 Dense FFN 拆出 Expert 和 Router，推导 top-k、负载均衡、通信和稀疏训练的代价。'
---

在第十七章里，SwiGLU 把每一个 Token 都送进了同一个 FFN。如果想增大模型容量，通常只能把矩阵加宽，同时为每一个 Token 付出成比例的计算开销。

**MoE（Mixture of Experts）** 换了一套思路：把「模型总共拥有多少参数」和「处理一个 Token 实际激活了多少参数」彻底分开。

## 29.1 先定义 Expert 与 Router

要实现稀疏激活，先得把原本一整块 FFN 拆成两个角色——干活的 `Expert`（专家网络）和派活的 `Router`（路由器）：

```java title="cs336/Expert.java"
public interface Expert {

    StateDelta forward(HiddenState input);
}

public record ExpertId(int value) {
}

public record ExpertChoice(ExpertId id, double weight) {
}

public interface Router {

    List<ExpertChoice> route(HiddenState input);
}
```

通常每个 `Expert` 本身就是一个完整的 FFN（比如一套拥有独立参数的 SwiGLU），而 `Router` 只是一个小巧的线性投影层，用来给当前 Token 计算全部 `E` 个专家的匹配分数：

```java
Vector logits = routerProjection.forward(x.value()); // E
Vector probabilities = softmax(logits);
List<ExpertChoice> choices = topK(probabilities, k);
```

离散挑选出哪几位专家由 `topK` 决定。这里的示例采用把选中概率重新归一化的路由权重方案；不过不同架构也可能直接保留原始的未归一化概率。

## 29.2 稀疏计算与聚合

拿到 `Router` 给出的选择列表后，MoE 层只激活被选中的那 `k` 个专家，把它们各自算出的增量按权重加起来：

```java title="cs336/MixtureOfExperts.java"
final class MixtureOfExperts implements Layer {

    private final List<Expert> experts;
    private final Router router;

    @Override
    public Vector forward(Vector input) {
        HiddenState x = new HiddenState(input);
        Vector result = Vector.zeros(input.dimension());
        for (ExpertChoice choice : router.route(x)) {
            Expert expert = experts.get(choice.id().value());
            result = result.add(
                    expert.forward(x).value().multiply(choice.weight()));
        }
        return result;
    }
}
```

```mermaid title="Top-2 路由"
flowchart TD
  A["HiddenState"] --> B["Router: E 个分数"]
  B --> C["Top-2: expert 1, expert 3"]
  A --> D["Expert 1"]
  A --> E["Expert 3"]
  C --> F["按路由权重求和"]
  D --> F
  E --> F
```

看懂这张图之后，有一个在写高效实现时绝对不能犯的错：千万不要先跑完所有 `E` 个 FFN，再把没选中的 `E - k` 个结果扔掉。那样做只是「参数选择稀疏」，计算量却一点都没有稀疏。

真正的实现必须先把当前 batch 里的 Token 按选中的 `ExpertId` 重新分组，批量执行各个专家的 GEMM，算完之后再还原回原来的 Token 顺序。

## 29.3 总参数与激活参数

代一组具体参数进去算算账。假设 `hiddenDim = 1024`、`intermediateDim = 2816`，每个 `Expert` 是无偏置 SwiGLU，共 `8` 个专家，每次路由 `top-2`：

```java
long expert = 3L * 1024 * 2816; // 8,650,752
int e = 8;
int k = 2;
long total = e * expert + 1024L * e;
long active = k * expert + 1024L * e;
```

```stats title="单层 MoE FFN 参数账" note="不含共享 Attention、Norm，忽略 bias。Router 计算所有 E 个分数。"
Expert 总参数及 Router | 69,214,208
每 Token 参与的 FFN 参数及 Router | 17,309,696
```

一个总参数约 `69M` 的稀疏 FFN，每个 Token 实际只需要跑大约 `17M` 的线性权重。但别忘了显存这本账：模型依然要把全部 `8` 个专家都留在显存里，它们对应的 AdamW 优化器状态也不会凭空消失。

## 29.4 路由器如何学习？

既然 `topK` 做的是一步离散的索引选择，在数学上不可导，那 `Router` 究竟是怎么跟着一起学到「谁擅长处理什么词」的？

玄机在于选中集合之后的乘法：虽然挑选索引本身没有常规导数，但对当前选中的那几个专家，连续的门控权重 `choice.weight()` 直接乘在专家输出上，是可以正常参与反向传播的。

于是，专家通过分到自己手里的 Token 获得梯度，不断精进；`Router` 则顺着门控权重以及下面的辅助目标拿到训练信号。顺便留意一个退化细节：如果选 `k = 1` 且把唯一权重强行归一化成 `1`，主损失对门控权重的偏导就会消失——这也是不少 `top-1` 设计刻意保留原始路由概率乘子的原因。

## 29.5 Expert Collapse 与负载均衡

如果放任 `Router` 自由竞争，训练往往会掉进 **Expert Collapse（专家坍缩）**：一旦 `Expert 0` 在早期碰巧表现好一点，路由器就会把越来越多 Token 塞给它；其余专家没数据可练、越来越差，最后所有请求全堵在同一个设备、同一个专家上。

为了监控并抑制这种倾斜，先统计各专家的实际分配比例和平均软概率：

```java title="cs336/RouterStats.java"
public record RouterStats(
        double[] hardFractions,
        double[] meanProbabilities) {
}
```

下面是一种 Switch Transformer 风格的辅助负载均衡损失（适用于 `top-1`、按 Token 统计）：

```java
double balanceLoss(RouterStats s) {
    int e = s.hardFractions().length;
    double sum = 0;
    for (int i = 0; i < e; i++) {
        sum += s.hardFractions()[i] * s.meanProbabilities()[i];
    }
    return e * sum;
}
```

理解这个公式时要抓住几点细节：

- `hardFractions` 是各专家实际分到的比例，源自离散计数，通常不对它求梯度；`meanProbabilities` 是 `Router` 给出的平均软概率，负责把梯度传回路由器。
- 当分发完全均匀（每家 `1 / E`）时，这个表达式恰好等于 `1`；一旦流量向少数专家集中，结果往往会明显大于 `1`。
- 实际训练时会乘上一个可调系数并持续监控专家负载，不能指望只靠这一项辅助损失就高枕无忧；推广到 `top-k` 时，还必须明确分母到底按 Token 数还是按 assignment 总数计算。

## 29.6 Capacity 与 Token Dispatch

即便加上了均衡损失，每个 batch 里各个专家拿到的 Token 数量依然会有随机起伏。为了方便固定设备上的张量形状，工程上常引入 **Capacity（专家容量）** 的上限：

```java
record Assignment(int tokenIndex, ExpertId expert, double weight) {
}

int capacity = (int) Math.ceil(capacityFactor * tokens * k / experts);
```

平均而言，每个专家会分到 `tokens × k / E` 个 assignment，乘上 `capacityFactor` 就是单个专家的缓冲区上限。围绕 Dispatch 有两项不可忽视的系统代价：

- **容量溢出处理**：固定 `capacity` 能让张量形状整整齐齐，但也可能发生溢出。遇到溢出究竟是直接丢弃部分专家的贡献、改派给其他专家，还是动态扩容，训练和推理两端的语义必须定义清楚；即便是支持 dropless（不丢 Token）的实现，背后同样需要复杂的负载调度。
- **Expert Parallelism 的通信成本**：多卡训练时往往把不同 `Expert` 放在不同设备上。Token 必须先跨卡发往目标专家，算完后再发回原设备，这通常会引入昂贵的 `all-to-all` 通信。如果通信延迟或小批量专家 GEMM 成了瓶颈，理论上省下来的激活 FLOPs 并不会自动兑现成墙上时间的加速。

## 29.7 MoE 并非单卡小显存的默认答案

把 Dense 和 MoE 放到一起权衡时，绝不能只看活跃参数这一个数，而是要同时比较总参数、活跃参数、峰值训练显存、跨卡通信、实际有效吞吐、模型质量，以及每个专家平均分到的训练 Token 数。

特别是在训练预算偏小的时候，如果每个专家都没见过足够多的样本，硬加专家数量反而可能适得其反。

参考 [Switch Transformers](https://arxiv.org/abs/2101.03961)。本章代码只表达 `top-k` 路由与加权聚合的逻辑规格，不包含完整的稀疏 Autograd、设备 dispatch 或分布式 Router。

下一卷：单设备已经装不下模型或算不过来时，我们需要把 Batch、矩阵、网络层或优化器状态分别拆到多张设备上。

---
title: '模型拥有的参数，不等于一次计算的参数'
subtitle: 'Mixture of Experts 与稀疏路由'
description: '从 Dense FFN 拆出 Expert 和 Router，推导 top-k、负载均衡、通信和稀疏训练的代价。'
---

第十七章的 SwiGLU 将每个 Token 送进同一个 FFN。要增加模型容量，通常必须增加这张矩阵的宽度，并为每个 Token 付出计算。MoE 尝试让总参数量与激活参数量分离。

## 29.1 先定义 Expert 与 Router

```java title="cs336/Expert.java"
public interface Expert {
    StateDelta forward(HiddenState input);
}
public record ExpertId(int value) {}
public record ExpertChoice(ExpertId id, double weight) {}
public interface Router {
    List<ExpertChoice> route(HiddenState input);
}
```

Expert 通常是一个完整的 FFN。Router 则是一个较小的线性层，为每个 Expert 产生分数。

```java
Vector logits = routerProjection.forward(x.value()); // E
Vector probabilities = softmax(logits);
List<ExpertChoice> choices = topK(probabilities,k);
```

top-k 负责选择离散的 Expert ID。这里采用将选中概率重新归一化的路由方案；不同架构也可能保留原始权重。

## 29.2 稀疏计算与聚合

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
            result = result.add(expert.forward(x).value()
                .multiply(choice.weight()));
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

不是先运行 E 个 FFN 再丢掉 E-k 个结果。那样参数虽稀疏选中，计算却不稀疏。实现必须将 Token 按 Expert 分组，批量执行各 Expert 的 GEMM，再还原原顺序。

## 29.3 总参数与激活参数

假设 hiddenDim=1024，intermediateDim=2816，每个 Expert 是无偏置 SwiGLU：

```java
long expert = 3L * 1024 * 2816; // 8,650,752
int e = 8, k = 2;
long total = e * expert + 1024L * e;
long active = k * expert + 1024L * e;
```

```stats title="单层 MoE FFN 参数账" note="不含共享 Attention、Norm，忽略 bias。Router 计算所有 E 个分数。"
Expert 总参数及 Router | 69,214,208
每 Token 参与的 FFN 参数及 Router | 17,309,696
```

因此一个总参数约 69M 的稀疏 FFN，不必每个 Token 都执行 69M 的线性权重。但它仍需要存储所有 Expert，AdamW 的状态也不会凭空消失。

## 29.4 路由器如何学习？

虽然 top-k 的索引选择不可直接求普通导数，但对于当前选中集合，连续的混合权重可以参与反向传播。专家通过收到的 Token 学习，Router 通过权重及辅助目标得到训练信号。选择 k=1 且将唯一权重归一为 1 时，主损失对该门控权重的梯度会消失；这也是某些 top-1 设计保留路由概率等机制的原因。

## 29.5 Expert Collapse 与负载均衡

如果 Router 总选 Expert 0，其他专家几乎没有训练机会，且所有任务拥堵在同一个设备。

```java title="cs336/RouterStats.java"
public record RouterStats(double[] hardFractions,
                          double[] meanProbabilities) {}
```

一种 Switch 风格的辅助损失（top-1、按 Token 计算）：

```java
double balanceLoss(RouterStats s) {
    int e = s.hardFractions().length;
    double sum = 0;
    for (int i = 0; i < e; i++)
        sum += s.hardFractions()[i] * s.meanProbabilities()[i];
    return e * sum;
}
```

hardFractions 是实际分发比例，通常不对离散计数求梯度；meanProbabilities 是 Router 的平均软概率。均匀分发时该表达式为 1，集中路由时往往更大。实际训练会乘一个可调系数，并监控专家负载，而不是假定辅助损失单独保证均衡。top-k 需要明确分母是 Token 还是 assignment 数。

## 29.6 Capacity 与 Token Dispatch

```java
record Assignment(int tokenIndex, ExpertId expert, double weight) {}
int capacity = (int)Math.ceil(capacityFactor * tokens * k / experts);
```

平均每个 Expert 获得 tokens×k/E 个 assignment。固定 capacity 能让设备 tensor shape 更整齐，却可能溢出。溢出策略包括丢弃部分专家贡献、改派、动态扩容；训练与推理语义必须明确。支持 dropless 的实现也需要负载调度。

Expert Parallelism 将不同 Expert 放在不同设备上。Token 发往所属专家，完成后再发回原设备，通常涉及 all-to-all 通信。若通信或专家小 GEMM 成为瓶颈，理论激活 FLOPs 的节约不会直接变成加速。

## 29.7 MoE 并非单卡小显存的默认答案

比较 Dense 和 MoE，要区分总参数、活跃参数、峰值训练显存、通信、有效吞吐、质量和每个专家得到的训练 Token 数。小预算下，如果每个专家都没见够数据，增加专家数量可能适得其反。

参考 [Switch Transformers](https://arxiv.org/abs/2101.03961)。代码表达 top-k 路由和加权聚合，不包含完整稀疏 Autograd、设备 dispatch 或分布式 Router。

下一卷：单设备已经无法容纳训练时，需要将 Batch、矩阵、网络层或优化器状态分别拆分。

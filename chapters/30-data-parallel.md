---
title: '每张 GPU 看不同数据，但更新同一个模型'
subtitle: 'Data Parallelism 与梯度归约'
description: '推导数据并行的数学等价条件、AllReduce、梯度同步与通信开销。'
---

从这一章开始进入分布式训练。

第二十二章的梯度累积，把大 Batch 沿「时间轴」拆成了多次串行计算；而 **Data Parallelism（数据并行，简称 DP）** 则把它沿「设备轴」摊开到多张 GPU 上同时处理。

每张设备各自持有一份相同的模型副本，各自消化不同的训练样本，最后通过网络把梯度同步到一起，共同决定下一步完全相同的参数更新。

## 30.1 定义 Rank 与 Process Group

要让多台设备配合干活，先在类型系统里把「当前进程是谁」以及「它和谁在同一个通信组」说清楚：

```java title="cs336/ParallelContext.java"
public record Rank(int value) {
}

public record ProcessGroup(List<Rank> members) {

    public ProcessGroup {
        members = List.copyOf(members);
    }

    public int size() {
        return members.size();
    }
}

public record ParallelContext(Rank rank, ProcessGroup group) {
}
```

这里的 `Rank` 是参与集合通信的进程标识，注意它不一定直接等于物理 GPU 编号。通信域中的进程总数称为 **world size**。在跨多台机器训练时，不同机器上的本地 GPU 编号完全可以重复（比如每台机器都有 `0` 号卡），但整个作业的全局 `Rank` 绝不能重复。

有了身份和分组，再定义一组常用的集合通信（collective）原语：

```java title="cs336/Collectives.java"
public interface Collectives {

    Tensor allReduceSum(Tensor local, ProcessGroup group);

    Tensor allGather(Tensor shard, ProcessGroup group, int axis);

    Tensor reduceScatterSum(Tensor full, ProcessGroup group, int axis);

    void broadcastInPlace(Tensor value, Rank root, ProcessGroup group);
}
```

使用集合通信有一条不可违背的铁律：组内所有参与者必须以完全一致的顺序调用相同的通信操作。只要有一个进程在等梯度做 `allReduceSum`，另一个进程却先跑去等参数做 `broadcastInPlace`，整个系统就可能永久卡死在通信屏障上。

## 30.2 为什么 DP 与大 Batch 等价？

假设我们有 `4` 张 GPU，每张卡每次读取 `2` 条等长的训练序列。所有副本都从同一组初始参数 `theta` 出发，第 `r` 张 GPU 独立算出自己本地的平均梯度 `g_r`，接着跨卡求和再除以设备数：

```java
Tensor globalGradient = allReduceSum(localGradient, group)
        .divide(group.size());
```

如果每张卡的本地 Batch 包含相同数量的有效 Token，这样求出的全局平均梯度，在数学上严格等于把所有样本合在一起作为一个大 Batch 算出来的梯度。只要初始参数、优化器状态和更新规则一致，所有副本更新完后的参数也就完全一致（忽略浮点舍入顺序与随机性带来的微末差异）。

看一个单参数的数值示例：

```data title="四张 GPU 的单参数梯度"
Rank | 本地平均梯度
0 | -4
1 | -2
2 | 2
3 | -4
```

四张卡的梯度求和为 `-8`，除以 `4` 得到 `-2`。每张 GPU 最终都拿这个 `-2` 去走优化器更新，而不是各用各的本地梯度。这里有一个常见陷阱：由于 AdamW 对梯度会做非线性变换，「各自先做一遍 AdamW 再平均权重」并不等价于「先平均梯度再做 AdamW」。

那如果不同 GPU 分到的有效 Token 数不一样多呢（比如样本长度不齐、填充了不同数量的 padding）？此时就不能直接除以卡数了，必须沿用第二十二章的思路——先把全局有效 Token 总数加起来，再拿未归一化的梯度总和去做一次统一除法：

```java
long n = allReduceSum(localValidTokens, group);
Tensor sum = allReduceSum(localGradSum, group);
Tensor mean = sum.divide(n);
```

注意这里的 `localGradSum` 必须是没有除以本地 Token 数的原始梯度之和，这样才能保证整批数据里每个有效 Token 的权重完全平等。

## 30.3 AllReduce 到底做了什么？

在逻辑语义上，`AllReduce` 把每张卡的局部张量归约起来，再把完全相同的结果发回每一张卡：

```mermaid title="AllReduce Sum"
flowchart LR
  A["Rank 0: g0"] --> R["Sum"]
  B["Rank 1: g1"] --> R
  C["Rank 2: g2"] --> R
  D["Rank 3: g3"] --> R
  R --> E["每个 Rank 都收到相同的 sum"]
```

虽然语义上等价于「把所有 Tensor 收集到 `Rank 0` 求和再广播回去」，但真这么干的话，`Rank 0` 的网卡带宽会瞬间成为全集群的死穴。

工业级实现（如 **Ring AllReduce**）把 `p` 张卡连成一个逻辑环，将张量切分成 `p` 份，分两步走完：先执行 `p - 1` 轮 `reduce-scatter`，让每张卡各自攒齐其中 `1/p` 分片的全局总和；再执行 `p - 1` 轮 `all-gather`，把各自负责的完成品拼回给所有人。每走一轮，每个 `Rank` 都只发出一份分片：

```java
record RingCost(int ranks, long tensorBytes) {

    double bytesSentPerRank() {
        return 2.0 * (ranks - 1) / ranks * tensorBytes;
    }
}
```

注意，这里算出来的是理想环形拓扑下每个 `Rank` 的发送字节数（接收量与之相近），而不是全网总流量。

代一组真实规模的数据进去感受一下：对于 `4` 张卡、`1 GB` 的梯度，每张卡在一次 `AllReduce` 里需要发送约 `1.5 GB`。就算有效单向链路带宽达到 `25 GB/s`，纯数据传输的时间下界也有大约 `60 ms`——这还没有计入每一轮的通信启动延迟、真实物理拓扑以及网络拥堵。

## 30.4 分布式训练步骤

把梯度统计、通信同步和参数更新串成一次完整的数据并行训练步：

```java title="cs336/DataParallelTrainer.java"
void step(TrainingBatch localBatch, ParallelContext ctx) {
    optimizer.zeroGrad();
    Loss localLossSum = model.lossSum(localBatch);
    localLossSum.backward();

    long tokens = collectives.allReduceSum(
            localBatch.validTokens(),
            ctx.group());
    if (tokens <= 0) {
        throw new IllegalStateException();
    }

    for (Parameter p : uniqueParameters(model)) {
        Tensor sum = collectives.allReduceSum(p.gradient(), ctx.group());
        p.gradient().copyFrom(sum.divide(tokens));
    }

    clipGradNorm(model.parameters(), 1.0);
    optimizer.step(scheduler.get(updateStep));
}
```

阅读这段教学实现时，记住两个关键前提和工程差距：

- 这段代码假定所有 `Rank` 拥有完全相同的参数结构、梯度 `dtype` 与遍历顺序（`uniqueParameters(model)`），并且 `localLossSum` 正确汇总了本卡所有有效 Token 的损失。
- 真实框架绝不会像上面的 `for` 循环那样对每个小参数单独发起一次集合通信，因为频繁发小包会被通信延迟拖垮。实际系统会把一批参数的梯度合并成较大的 **bucket**，按 bucket 统一发起通信。

## 30.5 通信可以与反向传播重叠

把梯度装进 bucket 之后，还能再往前走一步：让通信和反向传播的计算重叠（overlap）起来。

因为反向传播是从模型输出端倒着往输入端推进的，靠近输出层的参数梯度会最先算完，根本没必要傻等到整张计算图的梯度全算出来才开始同步：

```java
interface GradientBucket {

    boolean ready();

    AsyncCollective reduceAsync(ProcessGroup group);
}
```

一旦某个 bucket 里的全部梯度都 `ready()` 了，就可以立刻发起异步 `reduceAsync`，与此同时 GPU 继续回溯计算更早层的梯度。只需要在调用 `optimizer.step(...)` 之前等所有异步通信落地即可。唯一必须严格对齐的是：所有 `Rank` 必须采用完全一致的 bucket 划分和发起顺序。

当数据并行与梯度累积同时使用时，前几个 micro-batch 通常会暂停跨卡同步，只把梯度留在本地累加，直到最后一个 micro-batch 算完再一次性同步累积后的梯度，从而大幅减少通信次数。这里务必注意缩放别做重了：如果先前已经按本地平均值缩放过，最后再按全局平均值缩放时，千万不要重复除以 `world size`。

## 30.6 DP 为什么无法解决所有 OOM？

最后算一算普通数据并行下，每张 GPU 各自承担了哪些显存账目：

| 对象 | 每张 GPU（普通 DP） |
| --- | --- |
| 模型参数 | 完整副本 |
| 梯度 | 完整副本 |
| AdamW 状态 | 完整副本 |
| Activation | 本地 Micro Batch |

DP 可以线性扩充全局 Batch Size 与训练吞吐，但它并没有切分模型本身——每一张 GPU 依然必须完整塞下全部模型参数、全部梯度以及全部 AdamW 优化器状态。如果模型训练状态本身就已经装不下单卡显存了，再怎么增加 DP 副本数量也无济于事。

下一章：把一个 `LinearLayer` 的权重矩阵切开，让多张设备共同完成同一个 Token 的矩阵乘法。

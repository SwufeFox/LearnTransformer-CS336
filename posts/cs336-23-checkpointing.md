---
title: 再算一遍，换 77% 的显存：用强类型 Java 重讲 CS336（二十三）
description: 反向传播需要前向的中间结果，但这些结果都是算出来的——那就别存，等到需要时重算一遍。24 层模型的激活从 1536 MiB 降到 352 MiB，代价是总 FLOPs 从 3.0 涨到 4.0。
date: 2026-12-22
category: CS336
tags:
  - Java
  - CS336
  - Checkpointing
  - 显存
---

上一课我们通过梯度累积减少了同时处理的 Token 数量。

但即使 `microBatchSize = 1`，模型仍然可能 OOM——一条序列穿过几十层，反向传播要的中间结果一列就是几十份。

今天研究怎么用额外的计算量换显存空间。

## 第二十三课：Activation Checkpointing 激活值检查点

### 23.1 为什么反向传播需要保存 Activation？

回忆第八课的自动微分。

假设存在一个乘法：

```java
double c = a * b;
```

反向传播时：

```java
double gradA = gradC * b;
double gradB = gradC * a;
```

注意，算梯度不仅需要 `gradC`，还需要前向时的 `a` 和 `b`。

把这件事抽象成强类型接口：

```java title="cs336/DifferentiableOperation.java"
public interface DifferentiableOperation {

    ForwardResult forward(Tensor input);

    Tensor backward(Tensor outputGradient, SavedContext context);
}

public record ForwardResult(Tensor output, SavedContext context) {
}

public record SavedContext(List<Tensor> savedTensors) {
}
```

`SavedContext` 保存反向传播所需要的信息。

SiLU 的反向需要原始输入或足以算导数的中间结果；矩阵乘法需要参与乘法的两个输入矩阵。

这些被保存的中间张量，就是训练中 Activation Memory 的主要来源。

### 23.2 深层网络如何消耗显存？

假设有四层网络：

```java
HiddenStates x0 = embedding.forward(tokens);

HiddenStates x1 = layer1.forward(x0);
HiddenStates x2 = layer2.forward(x1);
HiddenStates x3 = layer3.forward(x2);
HiddenStates x4 = layer4.forward(x3);
```

每个 `forward` 都为之后的 `backward` 留下一些张量。

网络越深，留下的通常越多。Transformer 里尤其贵的是三样：QKV 投影的输出、FFN 的中间向量，以及朴素 Attention 的 `T × T` 权重矩阵——第十三课那 8 GiB 就是最后一个。

但这里有个值得追问的地方：

这些中间结果都是算出来的，为什么一定要存着？

### 23.3 Recomputation：重计算

考虑一个纯函数：

```java
double compute(double input) {

    double a = input * 2.0;

    double b = Math.sin(a);

    return b * b;
}
```

只要输入没变，再执行一遍就能重新得到 `a` 和 `b`：

```java
double first = compute(3.0);

double second = compute(3.0);

// first == second
```

于是可以换一种策略：

```java
// Forward
Tensor output = layer.forward(input);

// 不保存内部中间结果

// Backward
Tensor recomputed = layer.forward(input);

// 利用重新计算的中间结果求导
```

这就是 Recomputation（重计算）。

它没有改变任何计算规则，只改变了中间结果的生命周期。

### 23.4 Activation Checkpointing

当然不必全部丢掉。

可以挑一些关键位置，把状态留下来。这些位置就是 Checkpoint。

假设网络有六层，每两层建一个检查点：段与段之间的边界留下，段内部的激活算完就释放。

```sketch title="六层、三个检查点" note="盒子是层，橙色横线是保留下来的边界，段内部的前向结果在反向开始前就被释放了。"
<svg viewBox="0 0 704 200">
  <rect class="panel" x="0" y="0" width="704" height="200" rx="10"/>
  <text class="caps" x="24" y="26">ACTIVATION CHECKPOINTING</text>
  <g class="node plain"><rect x="24" y="56" width="88" height="36" rx="3"/><text class="mid" x="68" y="80">L0</text></g>
  <g class="node plain"><rect x="124" y="56" width="88" height="36" rx="3"/><text class="mid" x="168" y="80">L1</text></g>
  <g class="node plain"><rect x="224" y="56" width="88" height="36" rx="3"/><text class="mid" x="268" y="80">L2</text></g>
  <g class="node plain"><rect x="324" y="56" width="88" height="36" rx="3"/><text class="mid" x="368" y="80">L3</text></g>
  <g class="node plain"><rect x="424" y="56" width="88" height="36" rx="3"/><text class="mid" x="468" y="80">L4</text></g>
  <g class="node plain"><rect x="524" y="56" width="88" height="36" rx="3"/><text class="mid" x="568" y="80">L5</text></g>
  <path class="edge" d="M24 118 H212" />
  <path class="edge" d="M224 118 H412" />
  <path class="edge" d="M424 118 H612" />
  <g class="node orange"><rect x="24" y="96" width="88" height="5" rx="2"/></g>
  <g class="node orange"><rect x="224" y="96" width="88" height="5" rx="2"/></g>
  <g class="node orange"><rect x="424" y="96" width="88" height="5" rx="2"/></g>
  <text class="small" x="118" y="138">Segment 0 · 2 层</text>
  <text class="small" x="318" y="138">Segment 1 · 2 层</text>
  <text class="small" x="518" y="138">Segment 2 · 2 层</text>
  <text class="small" x="24" y="168">前向完成后，只有三条橙线和最终输出还活着。</text>
  <text class="small" x="24" y="188">反向时从最近的橙线开始，把那一整段重新跑一遍。</text>
</svg>
```

前向结束后，我们只需要保留各段的输入边界和最终输出。

反向传播时，从最近的 Checkpoint 开始重新计算对应 Segment。

### 23.5 定义强类型接口

先把若干 `TransformerBlock` 封成一个计算区间：

```java title="cs336/Segment.java"
public record Segment(List<TransformerBlock> blocks) {

    public Segment {
        blocks = List.copyOf(blocks);
    }

    public HiddenStates forward(HiddenStates input) {

        HiddenStates x = input;

        for (TransformerBlock block : blocks) {
            x = block.forward(x);
        }

        return x;
    }
}
```

再定义检查点：

```java title="cs336/ActivationCheckpoint.java"
public record ActivationCheckpoint(Segment segment, HiddenStates savedInput) {
}
```

注意这里没有保存 Segment 内部每一层的结果：只留下 Segment 本身的引用，以及重跑它所需的那个输入。

前向结果：

```java title="cs336/CheckpointedForwardResult.java"
public record CheckpointedForwardResult(
        HiddenStates output,
        ActivationCheckpoint checkpoint) {
}
```

### 23.6 Forward：不记录内部计算图

假设自动微分引擎支持两种执行模式：

```java title="cs336/ExecutionMode.java"
public enum ExecutionMode {

    RECORD_AUTOGRAD,

    NO_AUTOGRAD
}
```

普通 Forward：

```java
HiddenStates output = engine.run(
        segment,
        input,
        ExecutionMode.RECORD_AUTOGRAD);
```

Checkpointed Forward：

```java title="cs336/CheckpointedForward.java"
static CheckpointedForwardResult forward(Segment segment, HiddenStates input) {

    HiddenStates output = engine.run(
            segment,
            input,
            ExecutionMode.NO_AUTOGRAD);

    return new CheckpointedForwardResult(
            output,
            new ActivationCheckpoint(segment, input));
}
```

`NO_AUTOGRAD` 只是不记录 Segment 内部的计算图，不代表这个 Segment 不参与训练。

外部的自动微分引擎仍然要记录「整个 Checkpoint 操作」以及它自定义的反向规则。

### 23.7 Backward：重新构建计算图

定义梯度和带 tape 的前向结果：

```java title="cs336/Tracing.java"
public record HiddenGradient(Tensor value) {
}

public interface AutogradTape {

    HiddenGradient backward(HiddenGradient outputGradient);
}

public record TracedForward(HiddenStates output, AutogradTape tape) {
}
```

现在实现 Checkpoint 的反向：

```java title="cs336/CheckpointedBackward.java"
static HiddenGradient backward(
        ActivationCheckpoint checkpoint,
        HiddenGradient outputGradient) {

    // 重新执行前向，这次记录计算图
    TracedForward replay = engine.trace(
            checkpoint.segment(),
            checkpoint.savedInput());

    // 用重建的计算图做反向
    return replay.tape().backward(outputGradient);
}
```

这里约定 `tape.backward()` 把参数梯度累加到模型的 `Parameter` 中，并返回 Segment 输入的梯度——累加而不是覆盖，又是第八课那个 `+=`。

整个反向过程不需要再碰 Optimizer。

```mermaid title="一次 checkpointed 段的三个阶段" note="中间那步是重算，它同时补出了计算图和那一段的参数梯度。"
flowchart TD
  A["Forward · NO_AUTOGRAD<br/>只算出输出"] --> B["只留下 (segment, 输入)"]
  B --> C["Backward 从下游收到输出梯度"]
  C --> D["replay：trace(segment, 输入)"]
  D --> E["tape.backward(输出梯度)"]
  E --> F["参数梯度 += ，返回输入梯度"]
```

### 23.8 究竟能节省多少显存？

假设一个教学模型：

```java title="cs336/MemoryConfig.java"
public record MemoryConfig(
        int numLayers,
        long activationBytesPerLayer,
        long checkpointBytes) {
}
```

配置：

```java
int numLayers = 24;

long activationPerLayer = 64 * MiB;

long checkpointSize = 16 * MiB;
```

普通训练需要保留全部内部 Activation：

```java
long memory = numLayers * activationPerLayer;

// 1536 MiB
```

用 Checkpointing，把网络分成六个 Segment，每段四层：

```java
long savedCheckpoints = 6 * checkpointSize;
// 96 MiB

long activeSegment = 4 * activationPerLayer;
// 256 MiB
```

```stats title="24 层，每层内部缓存 64 MiB" meta="每段 4 层，共 6 段" note="简化估算：检查点与段内缓存独立计量，不含参数、梯度、优化器和临时缓冲区。"
## 普通训练
全部 Activation | 1,536 MiB | 24 × 64 MiB
## Checkpointing
检查点存储 | 96 MiB | 6 × 16 MiB
重计算区间缓存 | 256 MiB | 4 层同时在算
估算合计 | 352 MiB | 22.9% of 1,536
```

从 1536 MiB 降到 352 MiB，省掉 77%。

注意一个有意思的权衡：检查点太多，保存点本身就占空间；检查点太少，每次重算要恢复的中间结果又太多。

段的大小本身也是要调的超参数。极端情况下每段一层，检查点存储就退化成一整份激活。

### 23.9 代价是什么？

以 Dense 矩阵乘法为主的计算，反向传播大约需要两倍于前向的 FLOPs。

普通训练：

```java
double forward = 1.0;
double backward = 2.0;

double total = forward + backward;

// 3.0
```

完整重计算：

```java
double total = forward
             + forward  // Recomputation
             + backward;

// 4.0
```

```data title="一次训练步的 FLOPs（相对值）" bars="总 FLOPs" note="反向 = 2 × 前向的粗估。实际运行时间还取决于算子、显存带宽和硬件利用率。"
配置 | Forward | Recompute | Backward | 总 FLOPs
普通训练 | 1.0 | 0.0 | 2.0 | 3.0
完整 Checkpointing | 1.0 | 1.0 | 2.0 | 4.0
```

在这个简化模型下，总 FLOPs 增加约 33%。

用 33% 的计算换 77% 的激活显存——值不值，取决于瓶颈在算力还是在显存。如果显存不够根本跑不起来，那这笔交换没有第二个选项。

### 23.10 重计算真的完全等价吗？

有一个重要的隐藏约束：两次 Forward 必须具有相同的计算语义。

例如：

```java
Tensor forward(Tensor input) {

    return dropout.apply(input);
}
```

如果 Dropout 在两次 Forward 里生成不同的随机遮罩，重建的计算图就不再对应原来的计算过程——你会拿到一个「看起来正常」的错梯度。

所以实际的 Checkpoint 还要保存随机数生成器的状态：

```java title="cs336/ActivationCheckpoint.java"
public record ActivationCheckpoint(
        Segment segment,
        HiddenStates savedInput,
        RandomGeneratorState randomState) {
}
```

重算前恢复对应状态，算完再恢复外部状态。

同理，两次 Forward 之间模型参数不能变（这也是为什么 checkpointing 与梯度累积的 `step()` 位置必须配合好），修改内部状态的算子也要单独处理。

这些是保证梯度正确性的工程约束——它们不会抛异常，只会让 loss 曲线变得莫名其妙。

这里仍是教学级接口，随机状态管理和完整的 Tensor Autograd 后端都还没实现。

### 23.11 到目前为止的显存优化手段

| 技术 | 节省什么 | 代价 |
| --- | --- | --- |
| Gradient Accumulation | Batch 相关 Activation | 可能降低吞吐率 |
| Activation Checkpointing | 深层网络的 Activation | 额外 FLOPs |
| Weight Tying | 模型参数及训练状态 | 减少独立参数的自由度 |

这些技术都没有改变浮点数本身的存储方式。

我们的 `Tensor` 仍然是：

```java
public final class Tensor {

    private final float[] data;
}
```

Java 的 `float` 占 32 bit，四个字节。

那如果把每个数的存储开销减半呢？

```java title="cs336/DType.java"
public enum DType {

    FP64,
    FP32,
    FP16,
    BF16,
    FP8
}
```

下一课：Floating Point 与 Mixed Precision（浮点数与混合精度训练）。

我们要从浮点数的二进制结构开始，理解 FP16 为什么容易溢出、BF16 为什么适合训练 LLM，以及为什么降低精度有时不但省显存，还能顺带把计算速度提高一大截。
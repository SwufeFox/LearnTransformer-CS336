---
title: '预训练会续写，指令训练让它学会回答'
subtitle: 'Mid-training、SFT、Loss Mask 与 LoRA'
description: '从对话序列化和监督位置推导指令微调，理清继续预训练、全参 SFT 与低秩适配的边界。'
---

预训练模型学会的是语料的条件概率分布。

如果你直接输入一个问题，它可能会顺着网页的惯性继续写出另一个问题、一段标题，或者一段论坛闲聊，而不是老老实实给出答案。

SFT（Supervised Fine-Tuning，有监督微调）并没有发明新的损失函数——它依然使用下一 Token 交叉熵，改变的只是训练样本的组织方式，以及哪些位置需要承担监督信号。

## 45.1 Base Model 与 Post-training

从预训练到最终对齐，一个模型通常会经历几个目标不同的阶段：

```java title="cs336/TrainingPhase.java"
enum TrainingPhase {
    PRETRAINING,
    MID_TRAINING,
    SUPERVISED_FINETUNING,
    PREFERENCE_ALIGNMENT,
    REASONING_RL
}
```

每个阶段的侧重点不同：

- **Pretraining**：在广泛语料上学习通用的条件概率分布。
- **Mid-training**：继续沿用语言模型目标，但调整数据配比，用来强化特定领域知识或长上下文、推理等基础能力。
- **Post-training**：转向生成行为本身，重点关注指令遵循、偏好对齐以及可验证任务的成功率。

这些阶段之间的界线并非所有项目都采用完全相同的命名。

真正关键的工程纪律只有一条：每个阶段都应当有独立的数据版本、目标函数、算力预算与评估指标。千万不要因为训练数据看起来像「对话」，就下意识认定自己在做强化学习。

## 45.2 对话数据不是一条无结构字符串

在代码里，多轮对话不应该一上来就揉成一团字符串，而应当先用强类型把角色和轮次边界表达清楚：

```java title="cs336/Conversation.java"
enum Role {
    SYSTEM,
    USER,
    ASSISTANT,
    TOOL
}

record Message(Role role, String content) {
}

record Conversation(List<Message> messages) {

    public Conversation {
        messages = List.copyOf(messages);
    }
}
```

模型最终读到的仍然是 Token 序列，因此我们需要一个确定的 Chat Template，把 `Role`、消息边界和正文序列化成一维流。例如：

```text
<BOS><SYSTEM>你是一名助手<EOM>
<USER>1+1 等于多少？<EOM>
<ASSISTANT>2<EOM><EOS>
```

注意，这里写出的只是一个人为构造的教学模板，并不对应某个具体的商业模型。

工程上最容易踩的坑在于**训练与推理的模板漂移**：模板 token、特殊 token 和终止符必须与预训练词表及推理接口严格兼容。如果训练时用模板 A、线上推理却换成了未经训练的模板 B，模型收到的就是另一套分布，表现往往会断崖式下跌。

## 45.3 Loss Mask：哪些位置应该学？

在最常见的 assistant-only SFT 中，系统提示和用户输入只是「条件上下文」，并不是我们要模型自己开口生成的内容。

因此前向传播时要保留完整的因果上下文，但计算交叉熵损失时，只在助手回答对应的 `target` 位置上累加。把这件事写进 Batch 的类型定义里：

```java title="cs336/SupervisedBatch.java"
record LossMask(boolean[][] active) {
}

record SupervisedBatch(
        TokenIdTensor input,
        TokenIdTensor target,
        LossMask mask) {
}
```

用一个极小的序列例子，把自回归错位（shift）和掩码位置对齐着看一遍：

```data title="SFT 序列错位（简化示意）"
当前位置 input | 下一个 target | target 参与 Loss
BOS | USER | 否
USER | Q | 否
Q | EOM | 否
EOM | ASSISTANT | 否
ASSISTANT | A | 是
A | EOM | 是
EOM | EOS | 否
```

在这个例子里，我们只监督答案正文 `A` 与助手结束符 `EOM`，其余位置全部跳过。至于是否监督 role 标记、`EOS` 本身，或者多轮对话中的哪几轮 assistant turn，属于模板策略，必须在全链路保持明确且一致。

这里有一个极易写反的细节：**`mask` 对齐的是 `target`，而不是 `input`**。当 `input` 是 `ASSISTANT` 标记时，模型正在预测答案的第一个 Token，所以这一步必须计入损失；而 `input` 是 `EOM` 时，对应位置通常不监督或按模板规则处理。

有了对齐好的 `SupervisedBatch`，求平均损失的循环就很直接：

```java
Loss sum = Loss.zero();
long valid = 0;

for (int b = 0; b < B; b++) {
    for (int t = 0; t < T; t++) {
        if (!batch.mask().active()[b][t]) {
            continue;
        }
        sum = sum.add(crossEntropy(logits.at(b, t), batch.target().get(b, t)));
        valid++;
    }
}

if (valid == 0) {
    throw new IllegalArgumentException("no supervised tokens");
}
Loss mean = sum.divide(valid);
```

写这段代码时要盯紧两件事：

- 这里的 `Loss` 必须是可微类型；如果把每一步的结果拆成普通 `double` 再重新包装成 `Loss`，就会直接切断 Autograd 计算图。
- 虽然用户 Token 对应的位置不直接产生损失，但它们依然通过因果 Attention 影响助手 Token 的隐藏状态，因此生成这些特征的相关参数同样会从下游收到梯度。

## 45.4 Packing 与边界

真实对话数据往往长短不一。把许多条短对话拼进一条固定长度的序列（Packing），可以大幅减少 padding 带来的算力浪费。

但 Packing 立刻带来一个隐藏问题：如果你不希望后一条对话去「偷看」前一条对话的内容，光在中间插一个 `<EOS>` 是不够的。因果掩码必须升级成 segment-aware causal mask，同时还得明确位置编码（如 RoPE）在进入新 segment 时是否重置：

```java
boolean allows(int q, int k, int[] segmentIds) {
    return k <= q && segmentIds[q] == segmentIds[k];
}
```

当然，有些训练策略会刻意允许跨文档注意力，以利用更长的上下文窗口。无论选哪一种，都要把训练定义记录清楚——千万别把 packing 之后跨样本的答案泄漏，误判成模型能力真的提升了。

## 45.5 Full Fine-Tuning 与 LoRA

全参微调（Full Fine-Tuning）会更新模型里的所有权重，显存里也就必须为每个参数保留梯度和优化器状态。

LoRA（Low-Rank Adaptation）的思路则是冻结原有权重矩阵 `W`，只在一旁并联训练一个低秩增量。沿用前文 `W: [out, in]` 的存储约定，我们定义 `A: [rank, in]` 和 `B: [out, rank]`：

```java title="cs336/LoRALinear.java"
final class LoRALinear implements Layer {

    private final FrozenLinear base;
    private final LinearLayer a; // in -> rank，无 bias
    private final LinearLayer b; // rank -> out，无 bias
    private final double scale;

    @Override
    public Vector forward(Vector input) {
        Vector delta = b.forward(a.forward(input)).multiply(scale);
        return base.forward(input).add(delta);
    }
}
```

注意初始化与缩放的两个关键细节：

- `scale` 常取 `alpha / rank`，用来控制低秩支路的步幅量级。
- 通常让 `A` 随机初始化、`B` 初始化为全零。这样训练第 0 步时增量为零，模型行为与冻结的 `base` 完全一致，同时 `B` 在反向传播时依然能从非零的 `a.forward(input)` 拿到梯度。如果把 `A` 和 `B` 都初始化为零，两者的初始梯度都会是零，支路根本学不动。

以一个常见的方阵线性层为例，看看可训练参数量的差距：

```data title="4096 → 4096 的无偏置线性层" bars="可训练参数"
策略 | 可训练参数
全参更新 | 16777216
LoRA rank 8 | 65536
LoRA rank 16 | 131072
LoRA rank 64 | 524288
```

用 LoRA 时，很容易对显存和算力产生两个误解：

- LoRA 省下的是可训练参数对应的**梯度与优化器状态**，但并不会消除 `base` 权重的前向计算量；反向传播也依然要穿过冻结的基础网络，才能把梯度一路传回给 adapter。
- 如果 `base` 保持 FP16 或 BF16，部署前可以直接把 `BA` 按 `scale` 合并进 `W`，做到推理零额外开销；但如果基础权重是量化存储的，合并后再重新量化往往会引入精度损失，需要额外处理。至于 QLoRA（把冻结的基础模型先量化，再在上面训练低秩参数），也同样依赖对应的反量化与融合 kernel 支持。

## 45.6 SFT 如何验证？

做完微调之后，不能只盯着训练集的交叉熵往下掉就宣布大功告成。

对照评估时，应当在相同对话数据和推理模板下对比基础模型、全参 SFT 与 LoRA，重点检查五项指标：

- 保留指令集上的任务成功率
- 目标领域任务的实际表现
- 通用能力的回归情况（是否出现灾难性遗忘）
- 输出格式与终止符的正确率
- 推理部署的显存与延迟成本

记住，训练数据里的答案绝不能拿来充当独立测试集。把每一次微调实验的契约完整记下来：

```java
record FineTuneRun(
        String baseCheckpoint,
        String templateHash,
        String datasetHash,
        String adapterConfigHash,
        long supervisedTokens) {
}
```

最后留一句清醒的边界：如果一个小模型原本完全无法完成某一类复杂推理，千万不要仅凭 SFT Loss 下降就断言它「学会了」这项能力——很多时候，它只是背下了训练答案的表面格式与措辞而已。

参考 [InstructGPT](https://arxiv.org/abs/2203.02155)、[LoRA](https://arxiv.org/abs/2106.09685)、[QLoRA](https://arxiv.org/abs/2305.14314)。

下一章：很多任务根本没有唯一的标准答案，我们需要用人类或规则的「偏好」来定义什么叫更好的回答。

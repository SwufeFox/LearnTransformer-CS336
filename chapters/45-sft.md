---
title: '预训练会续写，指令训练让它学会回答'
subtitle: 'Mid-training、SFT、Loss Mask 与 LoRA'
description: '从对话序列化和监督位置推导指令微调，并区分继续预训练、全参 SFT 和低秩适配。'
---

预训练的模型学习了语料的条件概率。如果输入一个问题，它可能继续写另一个问题、网页标题或者论坛对话，而不是直接给出答案。SFT（Supervised Fine-Tuning）依然使用下一 Token 交叉熵，但改变训练样本及参与监督的目标位置。

## 45.1 Base Model 与 Post-training

```java title="cs336/TrainingPhase.java"
enum TrainingPhase {
    PRETRAINING, MID_TRAINING, SUPERVISED_FINETUNING,
    PREFERENCE_ALIGNMENT, REASONING_RL
}
```

Pretraining 通常在广泛语料上学习分布。Mid-training 可以继续使用语言模型目标，改变数据配比，加强某些领域或推理能力。Post-training 则更强调遵循指令、偏好、可验证任务成功率等生成行为。界线并非所有项目都采用同一命名。

关键在于：每个阶段应有独立的数据版本、目标函数、预算与评估指标。不能因为训练数据看起来像对话，就自动认定算法是 RL。

## 45.2 对话数据不是一条无结构字符串

```java title="cs336/Conversation.java"
enum Role { SYSTEM, USER, ASSISTANT, TOOL }
record Message(Role role,String content) {}
record Conversation(List<Message> messages) {
    public Conversation { messages=List.copyOf(messages); }
}
```

模型最终还是读 Token。因此需要一个确定的 Chat Template，将 role、边界和文本序列化。例如：

```text
<BOS><SYSTEM>你是一名助手<EOM>
<USER>1+1 等于多少？<EOM>
<ASSISTANT>2<EOM><EOS>
```

这是人为构造的模板，不对应某个具体商业模型。模板 token、特殊 token 以及终止符必须与预训练/推理接口兼容。训练时使用模板 A、推理时改成未经训练的模板 B，模型接收到的是不同分布。

## 45.3 Loss Mask：哪些位置应该学？

对于常见的 assistant-only SFT，用户输入和系统提示只是条件，不是我们要求模型主动生成的目标。保留完整因果上下文，但只在助手答案对应的 target 上计算损失。

```java title="cs336/SupervisedBatch.java"
record LossMask(boolean[][] active) {}
record SupervisedBatch(TokenIdTensor input,TokenIdTensor target,
                       LossMask mask) {}
```

用一个极小例子追踪 shift：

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

这里选择监督答案正文与助手结束符，其他位置不计。是否监督 role 标记、EOS 或多个 assistant turn 属于模板策略，需要明确一致。注意 mask 对齐的是 target，不是 input。`ASSISTANT` 标记作为输入时预测的是答案第一个 Token。

```java
Loss sum = Loss.zero();
long valid = 0;
for (int b=0;b<B;b++) {
    for (int t=0;t<T;t++) {
        if (!batch.mask().active()[b][t]) continue;
        sum = sum.add(crossEntropy(logits.at(b,t),batch.target().get(b,t)));
        valid++;
    }
}
if (valid==0) throw new IllegalArgumentException("no supervised tokens");
Loss mean = sum.divide(valid);
```

这里的 `Loss` 是可微类型；若把每一项提取成普通 `double` 再重新创建 Loss，就会切断 Autograd。虽然用户 Token 不计损失，它们仍可以通过因果 Attention 影响助手预测，相关参数也会获得梯度。

## 45.4 Packing 与边界

把许多短对话拼进一条固定长度序列可以减少 padding。若不希望后一条对话读取前一条，需使用 segment-aware causal mask，而不只是插 EOS。位置编码也要明确是否在新 segment 重置。

```java
boolean allows(int q,int k,int[] segmentIds) {
    return k<=q && segmentIds[q]==segmentIds[k];
}
```

如果选择允许跨文档注意力，也应明确记录这种训练定义。不能误把 packing 后跨样本的答案泄漏当成模型能力提升。

## 45.5 Full Fine-Tuning 与 LoRA

全参数 SFT 对所有权重执行更新。LoRA 保留原有矩阵 W，只训练低秩增量。沿用前文 W:[out,in] 的存储约定，定义 A:[rank,in]，B:[out,rank]。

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

scale 常取 alpha/rank。通常 A 随机初始化，B 初始化为零，使开始时增量为零，但 B 仍可获得梯度。若 A、B 都为零，初始两者梯度也为零。

```data title="4096 → 4096 的无偏置线性层" bars="可训练参数"
策略 | 可训练参数
全参更新 | 16777216
LoRA rank 8 | 65536
LoRA rank 16 | 131072
LoRA rank 64 | 524288
```

LoRA 节省训练参数、梯度与优化器状态，不会消除基础权重的前向计算，也仍需反向穿过冻结网络将梯度传给 adapter。若 base weight 保持 FP16/BF16，可以在部署前将 BA 按正确尺度合并进 W；量化权重合并与重新量化需要额外处理。QLoRA 将冻结基础模型量化，再训练低秩参数，仍需相应 kernel 支持。

## 45.6 SFT 如何验证？

选择基础模型、全参或 LoRA、相同的对话数据和推理模板。分别测：保留指令集成功率、领域任务、通用能力回归、格式终止符正确率与服务成本。训练数据中的答案不能直接充当独立测试。

```java
record FineTuneRun(String baseCheckpoint,String templateHash,
    String datasetHash,String adapterConfigHash,long supervisedTokens) {}
```

如果小模型完全无法完成某一类复杂任务，不能仅凭 SFT Loss 降低断言它获得了该能力。可能只学到训练答案的表面模式。

参考 [InstructGPT](https://arxiv.org/abs/2203.02155)、[LoRA](https://arxiv.org/abs/2106.09685)、[QLoRA](https://arxiv.org/abs/2305.14314)。下一章：有些任务无法给出唯一正确回答，需要用偏好与奖励描述「更好的回答」。

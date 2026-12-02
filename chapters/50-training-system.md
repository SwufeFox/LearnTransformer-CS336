---
title: '把所有接口接起来，才叫训练系统'
subtitle: '完整小模型工程、实验闭环与多模态扩展'
description: '从模型与数据契约到预算、测试、检查点、故障诊断、部署，以及多模态接口的扩展。'
---

一路从第一章的 `LanguageModel.predict(context)` 走来，我们依次定义好了张量、自动微分、Transformer、训练目标、分布式系统、Scaling Laws、数据工程与后训练。

最后一章不再引入新的核心算子。我们要做的是把前面四十九章的积木拼在一起，接成一个真正能跑、能恢复、也能被证伪的完整工程闭环。

## 50.1 先划清 Java 与设备后端的边界

如果把整本书讨论的组件收拢成一个清晰的项目目录，大致长这样：

```text
cs336/
  tensor/       Shape, DType, Storage, TensorOps
  autograd/     Tape, Parameter, Loss, Gradient
  nn/           Embedding, Linear, RMSNorm, SwiGLU
  attention/    RoPE, CausalMask, MHA, GQA, KVCache
  backend/      CPU reference, GPU runtime, collectives
  tokenizer/    ByteBPE, MergeTable, SpecialTokens
  data/         Document, DatasetManifest, BatchIterator
  training/     Optimizer, Schedule, Trainer, Checkpoint
  evaluation/   NLL, TaskEvaluator, PairedMetrics
  alignment/    SFT, DPO, Rollout, RLVR
  serving/      IncrementalModel, Scheduler, CacheAllocator
```

这里要先把边界说透：

- 这是一套推荐的概念模块划分，并不代表本书内容仓库里已经内置了全部可编译源码。
- CPU backend 负责给出可对拍的参考正确性，GPU backend 负责真正的高吞吐执行。
- Java 层可以通过 JNI、Foreign Function & Memory API 或服务边界去调用设备后端；而 CS336 官方课程作业使用的是 Python / PyTorch / Triton。强类型接口能帮你把契约钉死在编译期，但不会自动替你写出 GPU kernel、集合通信库或可微张量引擎。

## 50.2 唯一可信的配置

训练系统最怕「实验跑完了，却忘了当时是怎么配的」。把全部架构与训练超参收拢进同一个不可变配置：

```java title="cs336/ExperimentConfig.java"
record ExperimentConfig(
        DenseConfig model,
        int contextLength,
        int microBatchSize,
        int accumulationSteps,
        long targetTrainingTokens,
        AdamWConfig optimizer,
        PrecisionPolicy precision,
        String tokenizerHash,
        String datasetManifestHash,
        long seed) {
}
```

每次运行的全部产物，都必须绑定配置 hash、代码版本与数据版本。千万不要只在输出目录上写一个 `small-v2-good`——任何一份检查点都应当能反向还原出确切的模型结构、训练配方与输入语料。启动训练前，配置校验也要先把维度整除性、有效词表大小、上下文长度上限、支持的 dtype 以及计算预算检查一遍。

套用第 34 章的参数公式看一个虚构的教学配置：`V = 16,384`、`L = 12`、`D = 512`、`Hq = Hkv = 8`、`headDim = 64`、`FFN = 1408`、tied embedding，总计 `46,936,576` 个参数。

如果按 16 字节/参数的 AdamW 状态布局估算，仅持久训练状态就要占掉约 `716.2 MiB`——这还没算上 Activation、完整 Logits 与各类临时缓冲区。

```data title="教学模型的预算（非实际 GPU benchmark）"
训练 Token | 6ND 近似 FLOPs
1000000 | 2.816e14
10000000 | 2.816e15
100000000 | 2.816e16
1000000000 | 2.816e17
```

最后记住：实际吞吐必须实测。绝对不能因为模型权重只有几十 MB，就想当然认为它一定能在某张显卡上跑出高利用率。

## 50.3 先让正确性通过，再启动长训练

在烧第一度长训的电之前，先让一套硬核的验证套件全部绿灯：

```java title="cs336/ValidationSuite.java"
interface ValidationSuite {
    void tokenizerRoundTrip();
    void tensorShapeAndStride();
    void numericalGradientCheck();
    void causalIsolation();
    void optimizerOneStep();
    void accumulationEquivalence();
    void checkpointReplayEquivalence();
    void cacheDecodeEquivalence();
}
```

按依赖顺序一关一关过：

1. **Tokenizer 往返**：校验 `encode` / `decode`、特殊 Token、Unicode 边界以及 BPE 合并顺序。
2. **Tensor 基础运算**：核对 `shape`、`stride`、broadcast 规则与 CPU 参考 GEMM 数值。
3. **数值梯度对拍**：用小规模 FP64 有限差分验证 Autograd 算出来的梯度。
4. **因果隔离**：修改序列未来的某个 Token，检查过去所有位置的 logits 是否完全不受影响。
5. **单步优化器**：对一个极简模型手算一步 AdamW 更新，与代码输出逐项比对。
6. **工程等价性**：确认梯度累积、Activation Checkpointing 重计算以及 KV cache 增量解码与全量前向结果一致。

最后再补一关 **tiny overfit**：固定一个极小的 Batch，关掉随机增强与 Dropout，看训练 Loss 能不能迅速往下砸。能拟合极小 Batch 不代表模型一定泛化得好，但如果连一个极小 Batch 都拟合不动，几乎可以肯定训练目标、错位对齐、梯度链路或优化器里藏着 Bug。

## 50.4 定义可恢复的 Checkpoint

跑长训练时，机器重启和抢占是常态。别把这里的训练恢复点跟第 23 章的 Activation Checkpointing 搞混——前者是单步内部的显存换算力技术，这里的 `TrainingCheckpoint` 才是跨进程持久化的断点续训快照：

```java title="cs336/TrainingCheckpoint.java"
record TrainingCheckpoint(
        long successfulUpdates,
        long consumedTokens,
        ModelState model,
        OptimizerState optimizer,
        SchedulerState scheduler,
        RngState rng,
        DataCursor dataCursor,
        String configHash,
        Optional<LossScalerState> scaler) {
}
```

一次严谨的断点续训，必须把 optimizer moments、更新步数、学习率调度状态、数据游标、随机数状态以及 loss scaler 全部存下来。只存模型权重、重启后重新初始化优化器，根本算不上严格续训。

写盘过程也要防止写到一半断电把旧快照毁掉：

```java
Path tmp = checkpointStore.writeTemporary(snapshot);
checkpointStore.verifyHashes(tmp);
checkpointStore.publishAtomically(tmp);
```

在支持原子 `rename` 的本地或共享文件系统上，先写临时路径、校验 hash、再原子发布，可以杜绝半截文件覆盖 `latest`。如果是对象存储，就需要配合 manifest 与提交标记；而在分布式训练里，更要等到所有 Rank 都写完各自 shard 后，才能发布全局 checkpoint。

## 50.5 完整的训练 Step

把微批量梯度累积、混合精度缩放、溢出检查、梯度裁剪、学习率调度以及账本记录串进一个方法里：

```java title="cs336/Trainer.java"
void trainStep(List<TrainingBatch> micros) {
    long totalValid = micros.stream().mapToLong(TrainingBatch::validTokens).sum();
    if (totalValid <= 0) {
        throw new IllegalArgumentException();
    }
    optimizer.zeroGrad();
    double scale = scaler.scale();
    double nllSum = 0.0;

    for (TrainingBatch batch : micros) {
        BatchLogits logits = model.forward(batch.input());
        Loss sum = objective.lossSum(logits, batch.target(), batch.mask());
        nllSum += sum.value();
        sum.multiply(scale / totalValid).backward();
    }

    if (!allFiniteGradients(model.parameters())) {
        optimizer.zeroGrad();
        scaler.onOverflow();
        counters.recordSkipped(micros);
        return;
    }

    unscaleGradients(model.parameters(), scale);
    double gradNorm = globalGradNorm(model.parameters());
    clipGradNorm(model.parameters(), 1.0);
    optimizer.step(scheduler.get(counters.successfulUpdates() + 1));
    scaler.onSuccessfulStep();
    counters.recordUpdate(totalValid);
    monitor.record(nllSum / totalValid, gradNorm, counters.snapshot());
}
```

这是面向单 GPU 的概念实现，真正落地到集群时要注意两件事：

- 如果使用 BF16 或 FP32，可以直接令 `scale = 1.0`；扩展到多 GPU 时，要把损失缩放与梯度归约换成第 30 章的全局有效 Token 加权归约，并且所有 Rank 必须一致决定是否跳过溢出步。
- 一旦发生溢出并跳过更新，账本里一定要把「已经读过但没有产生有效更新的 Token」和「真正参与参数更新的 Token」分开记账，同时明确这批数据是否需要重试——千万别让糊涂计数器掩盖了悄悄丢掉的训练预算。

## 50.6 低预算实验怎么推进？

不管是做工程落地还是算法研究，最稳妥的节奏永远是从最小代价的验证一步步往外扩：

```mermaid title="工程与研究共用的迭代闭环"
flowchart TD
  A["CPU 正确性测试"] --> B["Tiny overfit"]
  B --> C["GPU profile + 显存测量"]
  C --> D["冻结 baseline 数据与配方"]
  D --> E["小规模 IsoFLOP / ablation"]
  E --> F["保留集与复现验证"]
  F --> G{"有可靠提升？"}
  G -->|否| H["记录失败，修正假设"] --> E
  G -->|是| I["扩大预算，保存 checkpoint"]
  I --> J["SFT / Alignment / Serving"]
```

动手之前先问自己一句：目标任务真的需要从零预训练吗？如果调用现有 API，或者用冻结编码器加轻量预测头就能解决问题，就不必为了「拥有一个自己的模型」而烧掉大量 GPU。只有当你的研究目标是新表示、新架构或新训练算法时，小模型配合高度可控的数据集才具备不可替代的实验价值。

实验推进期间，务必先冻结 baseline、记清随机种子，再按台阶放大预算。成本按实测吞吐估算，是否继续加码则由第 36 章的保留预算验证来拍板。失败的尝试同样要留在实验日志里——只留成功案例会制造严重的选择偏差。

## 50.7 故障排查按层次进行

训练一旦跑歪，最忌讳病急乱投医地把整个模型架构推倒重来。按症状先定位层位：

| 现象 | 先检查 |
| --- | --- |
| Tiny overfit 失败 | target shift、mask、Autograd、初始化、LR |
| Loss 突然变 NaN | logits/grad finite、dtype、溢出、坏数据 |
| 显存随步数增长 | 计算图引用、梯度清零、日志保留 Tensor |
| 梯度正常但验证不改善 | 数据泄漏、重复率、模型预算、目标错配 |
| GPU 利用率低 | 数据供给、kernel launch、batch、通信 |
| SFT Loss 降而任务不改善 | chat template、答案验证、分布变化 |
| RL reward 升而真实质量降 | verifier 漏洞、reward hacking、KL、长度 |

为每一类问题定义好可观测指标与最小对照测试，一次只排查一个假设。

## 50.8 一个可以验证的交付清单

当一轮训练真正准备交付时，交出去的不应该只有一个权重文件。预训练产物至少要配齐 `model checkpoint`、`tokenizer`、模型配置、`data manifest`、`training ledger` 与评估报告。

服务端必须能够从同一份 checkpoint 重新加载，并在完全一致的 chat template、采样参数与 KV cache 实现下跑通验证测试。经过量化、LoRA adapter 挂载或权重合并的版本，也各自需要独立的版本 ID：

```java
record ModelArtifact(
        String weightHash,
        String modelConfigHash,
        String tokenizerHash,
        String templateHash,
        String evaluationReportHash) {
}
```

最后再守住一条评估纪律：最终保留测试集只能在配方彻底定型后用来做一次验收评价，绝不能把它变成持续调参的反馈通道。此外，模型许可证、数据使用条款、已知能力边界与评估适用范围，同样是完整交付件的一部分。

## 50.9 额外扩展：多模态仍然是接口问题

CS336 2026 还延伸讨论了多模态对齐。

前面整本书的 Tokenizer 都建立在「输入是文本」这一假设之上。如果我们想让模型看懂图像、听懂音频或读取结构化时序数据，第一步不是把任意浮点数硬塞进文本词表，而是先把输入契约扩展清楚：

```java title="cs336/Modality.java"
sealed interface ModalityInput permits TextInput, ImageInput, AudioInput {
}

record TextInput(TokenSequence tokens) implements ModalityInput {
}

record ImageInput(Tensor pixels) implements ModalityInput {
}

record AudioInput(Tensor samples) implements ModalityInput {
}

interface ModalityEncoder<I extends ModalityInput> {
    HiddenStates encode(I input);
}

record EncodedModality(HiddenStates states, PositionMetadata positions) {
}
```

具体接入方式很直观：图像切成 patch 后交给视觉 Encoder 变成连续向量序列，音频按帧或编码单元处理；Encoder 的输出再经过一个 projector 对齐到语言模型的 `hiddenDim`，既可以直接拼进主序列当成视觉/音频 embedding，也可以通过 cross-attention 当成外部记忆读取：

```java
HiddenStates imageStates = visionProjector.forward(visionEncoder.encode(image));
HiddenStates textStates = tokenEmbedding.encodeSequence(text.tokens());
HiddenStates fused = packWithModalityBoundaries(imageStates, textStates);
```

接口虽然统一成了 `HiddenStates`，但几个底层细节依然躲不开：

- 必须重新定义位置编码、注意力 mask 与长度上限；图像 patch 不是普通文本 Token ID，通常不能直接套用原始 LM Head 去预测。如果模型只输出文本，就只在文本 target 上算交叉熵；如果要生成其他模态，就需要对应的 decoder 与目标函数。
- 训练策略上，可以先冻结预训练 Encoder 和 LLM，只训练轻量的 projector，之后再按需要逐步解冻。
- 评估时务必补齐对照消融——`text-only`、`modality-only`、完整融合，以及随机打乱或遮挡非文本模态——来验证效果提升确实来自新模态里的有效信息，而不是数据泄漏或额外参数量带来的错觉。多模态拼接本身并不会自动长出领域判断力。

## 50.10 回到最初的接口

绕了一整本书，再看一眼第一章写下的第一段代码：

```java
interface LanguageModel {
    ProbabilityDistribution predict(TokenSequence context);
}
```

五十章过去，这个接口签名连一个字母都没有变。

真正改变的，是我们终于看清了那一个 `ProbabilityDistribution` 背后究竟站着什么：从张量步幅与旋转位置编码，到梯度的累积、检查点重计算与显存账本，再到集群通信、Scaling 预算、推理缓存、语料清洗以及各种后训练反馈循环。

把整套系统压缩成四句话，刚好也是做模型时最稳的坐标系：

- **架构**决定模型理论上能算什么；
- **数据与目标**决定模型被要求学什么；
- **优化器与硬件**决定在给定预算内能学到多少；
- **独立评估**决定我们能否相信眼前的结果。

本书是依照 [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 2026 年课程主题组织的中文 Java 教学笔记，而不是斯坦福官方教材或可直接提交的课程作业解答。

至此，主线五十章全部结束。真正的下一步不是继续背诵术语，而是在一个规模克制、结论可证伪的小实验里，亲手把这些接口接成一套能跑通、能复现、也能被检验的真实系统。

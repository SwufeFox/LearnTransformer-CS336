---
title: '把所有接口接起来，才叫训练系统'
subtitle: '完整小模型工程、实验闭环与多模态扩展'
description: '从模型与数据契约到预算、测试、检查点、故障诊断、部署，以及多模态接口的扩展。'
---

我们从 `LanguageModel.predict(context)` 出发，定义了张量、可微运算、Transformer、训练目标、分布式系统、Scaling Laws、数据和后训练。最后一章不再引入一个新的核心算子，而是将这些组件组成一个能够被验证的工程闭环。

## 50.1 先划清 Java 与设备后端的边界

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

这是推荐的概念模块，不是声称本内容仓库已经包含这些可编译源码。CPU backend 负责正确性，GPU backend 负责高效实现。Java 可以通过 JNI、Foreign Function & Memory API 或服务边界调用设备后端；CS336 官方作业使用 Python/PyTorch/Triton。强类型接口不会自动替代 GPU kernel、通信库及可微张量后端。

## 50.2 唯一可信的配置

```java title="cs336/ExperimentConfig.java"
record ExperimentConfig(DenseConfig model,
    int contextLength, int microBatchSize, int accumulationSteps,
    long targetTrainingTokens, AdamWConfig optimizer,
    PrecisionPolicy precision, String tokenizerHash,
    String datasetManifestHash, long seed) {}
```

所有输出绑定配置 hash、代码版本与数据版本。不要只在文件名写「small-v2-good」，要能恢复真实架构、训练配方和输入数据。配置校验包括维度整除、有效词表、上下文限制、可用 dtype 和预算。

一个虚构的教学配置：V=16384、L=12、D=512、Hq=Hkv=8、headDim=64、FFN=1408、tied embedding。按第 34 章定义，共 46,936,576 参数。若采用 16 字节/参数的 AdamW 布局，持久训练状态约 716.2 MiB；这还不含 Activation、完整 Logits 与临时缓冲区。

```data title="教学模型的预算（非实际 GPU benchmark）"
训练 Token | 6ND 近似 FLOPs
1000000 | 2.816e14
10000000 | 2.816e15
100000000 | 2.816e16
1000000000 | 2.816e17
```

实际吞吐必须测量；不能因为模型权重只有几十 MB 就保证能在某张特定显卡上高效训练。

## 50.3 先让正确性通过，再启动长训练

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

第一关：tokenizer 的 encode/decode、特殊 Token、Unicode 与 BPE 合并顺序。第二关：Tensor shape、stride、broadcast 和参考 GEMM。第三关：小规模 FP64 有限差分验证 Autograd。第四关：修改未来 Token 后过去位置 logits 不应变化。第五关：对简单模型手算一次 AdamW 更新并比对。最后检查梯度累积、重计算及 KV cache 的等价性。

做一次 tiny overfit：固定一个很小的 Batch，关闭随机增强或 Dropout，检查训练 Loss 能否显著下降。通过这一关不代表泛化好，但不能拟合极小 Batch 通常意味着训练目标、数据对齐、梯度或优化器存在问题。

## 50.4 定义可恢复的 Checkpoint

```java title="cs336/TrainingCheckpoint.java"
record TrainingCheckpoint(long successfulUpdates,long consumedTokens,
    ModelState model,OptimizerState optimizer,SchedulerState scheduler,
    RngState rng,DataCursor dataCursor,String configHash,
    Optional<LossScalerState> scaler) {}
```

Activation Checkpointing 是步骤内部的重计算技术；这里的 checkpoint 是跨进程的持久训练恢复点。应保存 optimizer moments、step、学习率调度、数据游标、随机状态和 scaler。只保存模型权重然后重新初始化 optimizer，不是严格续训。

```java
Path tmp=checkpointStore.writeTemporary(snapshot);
checkpointStore.verifyHashes(tmp);
checkpointStore.publishAtomically(tmp);
```

在支持原子 rename 的同一文件系统中，可通过临时路径与发布操作避免半写文件成为 latest。对象存储等场景需要 manifest 和提交标记。分布式所有 Rank 的 shard 完成后才能发布全局 checkpoint。

## 50.5 完整的训练 Step

```java title="cs336/Trainer.java"
void trainStep(List<TrainingBatch> micros) {
    long totalValid=micros.stream().mapToLong(TrainingBatch::validTokens).sum();
    if (totalValid<=0) throw new IllegalArgumentException();
    optimizer.zeroGrad();
    double scale=scaler.scale();
    double nllSum=0.0;
    for (TrainingBatch batch:micros) {
        BatchLogits logits=model.forward(batch.input());
        Loss sum=objective.lossSum(logits,batch.target(),batch.mask());
        nllSum+=sum.value();
        sum.multiply(scale/totalValid).backward();
    }
    if (!allFiniteGradients(model.parameters())) {
        optimizer.zeroGrad(); scaler.onOverflow();
        counters.recordSkipped(micros); return;
    }
    unscaleGradients(model.parameters(),scale);
    double gradNorm=globalGradNorm(model.parameters());
    clipGradNorm(model.parameters(),1.0);
    optimizer.step(scheduler.get(counters.successfulUpdates()+1));
    scaler.onSuccessfulStep();
    counters.recordUpdate(totalValid);
    monitor.record(nllSum/totalValid,gradNorm,counters.snapshot());
}
```

此版本是假设单 GPU 的概念实现。BF16/FP32 可以令 scale=1；多 GPU 时改用第 30 章的全局 Token 加权归约，且所有 Rank 一致决定是否跳过更新。若跳过更新，需要区分已经消费但未贡献成功更新的数据 Token 与成功训练的 Token，明确是否重试该 Batch。不要让计数器掩盖丢失的训练预算。

## 50.6 低预算实验怎么推进？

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

先确定目标任务是否需要从零预训练。若 API 或冻结 encoder 加轻量预测头已满足任务，不必为「拥有一个模型」消耗大量 GPU。若研究目标是新表示、架构或训练算法，则小模型和可控制数据具有实验价值。

固定 baseline，记录随机种子，逐步增加训练预算。使用实际吞吐估计成本，再由第 36 章的保留预算验证决定是否扩大规模。失败也要保留结果，避免只记录成功实验导致选择偏差。

## 50.7 故障排查按层次进行

| 现象 | 先检查 |
| --- | --- |
| Tiny overfit 失败 | target shift、mask、Autograd、初始化、LR |
| Loss 突然变 NaN | logits/grad finite、dtype、溢出、坏数据 |
| 显存随步数增长 | 计算图引用、梯度清零、日志保留 Tensor |
| 梯度正常但验证不改善 | 数据泄漏、重复率、模型预算、目标错配 |
| GPU 利用率低 | 数据供给、kernel launch、batch、通信 |
| SFT Loss 降而任务不改善 | chat template、答案验证、分布变化 |
| RL reward 升而真实质量降 | verifier 漏洞、reward hacking、KL、长度 |

定义每个问题的可观测指标与对照测试，而不是一遇到问题就更换整个架构。

## 50.8 一个可以验证的交付清单

预训练输出至少应有 model checkpoint、tokenizer、模型配置、data manifest、training ledger、评估报告。服务端需要能从同一 checkpoint 重新加载，使用一致的 chat template、采样设置与 KV cache 测试。量化、LoRA adapter、模型合并后的版本都要具有独立 ID。

```java
record ModelArtifact(String weightHash,String modelConfigHash,
    String tokenizerHash,String templateHash,String evaluationReportHash) {}
```

最终测试集只能在选定配方后用来评价，不能作为持续优化的反馈通道。模型的许可证、数据使用条件、能力限制和评估范围也属于交付的一部分。

## 50.9 额外扩展：多模态仍然是接口问题

CS336 2026 还讨论多模态对齐。前面的 Tokenizer 假设输入是文本。如果换成图像、音频或结构化时序数据，首先需要改变输入契约，而不是将任意数字硬塞进词表。

```java title="cs336/Modality.java"
sealed interface ModalityInput permits TextInput,ImageInput,AudioInput {}
record TextInput(TokenSequence tokens) implements ModalityInput {}
record ImageInput(Tensor pixels) implements ModalityInput {}
record AudioInput(Tensor samples) implements ModalityInput {}
interface ModalityEncoder<I extends ModalityInput> {
    HiddenStates encode(I input);
}
record EncodedModality(HiddenStates states,PositionMetadata positions) {}
```

图像可切成 patch，再由视觉 Encoder 产生连续向量；音频可按帧或编码单元处理。Encoder 的输出经 projector 对齐到 LLM 的 hiddenDim，可以作为视觉/音频 embedding 插入序列，或通过 cross-attention 提供外部记忆。

```java
HiddenStates imageStates=visionProjector.forward(visionEncoder.encode(image));
HiddenStates textStates=tokenEmbedding.encodeSequence(text.tokens());
HiddenStates fused=packWithModalityBoundaries(imageStates,textStates);
```

这里仍需定义位置、mask 和长度策略；视觉 patch 不是普通文本 Token ID，不一定能直接使用原始 LM Head 预测。若模型输出文本，可只在文本 target 上计算交叉熵；若输出其他模态，则需要相应的 decoder/目标定义。

训练可以先冻结预训练 Encoder 和 LLM，仅训练 projector，再按需要逐步解冻。应通过 text-only、modality-only、融合、随机打乱/遮挡模态等对照实验，验证收益是否真正来自新输入的信息，而不是数据泄漏或额外参数。多模态融合不会自动涌现领域判断力。

## 50.10 回到最初的接口

```java
interface LanguageModel {
    ProbabilityDistribution predict(TokenSequence context);
}
```

这个接口一直没变。改变的是我们终于知道，概率分布背后需要哪些数值计算、数据结构、训练目标与系统资源。

架构决定模型可以计算什么，数据和目标决定它被要求学什么，优化器和硬件决定在给定预算内能学到多少，独立评估决定我们能否相信结果。

本书是依照 [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 2026 年课程主题组织的中文 Java 教学笔记，而不是斯坦福官方教材或可直接提交的课程作业解答。至此主线五十章结束。真正的下一步不是继续背术语，而是在一个小规模、可证伪的实验中把这些接口变成可执行系统。

# 目录

## 第一卷：把语言模型定义清楚

- [语言模型只是一个接口](chapters/01-language-model.md)
- [用 HashMap 训练一个语言模型](chapters/02-bigram.md)

## 第二卷：从向量到网络

- [Token 之间终于有了距离](chapters/03-embedding.md)
- [一千层线性层，等价于一层](chapters/04-linear-layer.md)
- [一条直线画不出 V 形](chapters/05-activation.md)

## 第三卷：目标函数与自动微分

- [为什么偏偏是对数](chapters/06-loss.md)
- [导数是斜率，梯度是方向](chapters/07-gradient.md)
- [前向算数值，反向传导数](chapters/08-autograd.md)

## 第四卷：张量与注意力

- [张量只是一个数组加一组 stride](chapters/09-tensor.md)
- [改形状，不搬数据](chapters/10-tensor-operations.md)
- [一个向量，两个职责](chapters/11-self-attention.md)
- [把「值得读」和「读什么」拆开](chapters/12-qkv.md)
- [参数量不变，显存变成平方](chapters/13-multi-head.md)
- [让点积自己知道距离](chapters/14-rope.md)

## 第五卷：组装与训练

- [稳定尺度，不必归零均值](chapters/15-rmsnorm.md)
- [每层只该产生一个增量](chapters/16-residual.md)
- [FFN 拿走了三分之二的参数](chapters/17-swiglu.md)
- [同一张表，读一行和乘一遍](chapters/18-lm-head.md)
- [错开一位，就是监督信号](chapters/19-teacher-forcing.md)
- [梯度大，不代表该跳得远](chapters/20-optimizer.md)
- [模型是怎么练炸的](chapters/21-schedule.md)
- [梯度可以加，参数不能动](chapters/22-gradient-accumulation.md)
- [再算一遍，换 77% 的显存](chapters/23-checkpointing.md)

## 第六卷：计算系统与稀疏架构

- [不是每个浮点数都值得存 32 位](chapters/24-mixed-precision.md)
- [算力和带宽是两本不同的账](chapters/25-resource-accounting.md)
- [GPU 慢在等待数据，不只慢在计算](chapters/26-gpu-kernels.md)
- [不把 T×T 矩阵写进显存](chapters/27-flash-attention.md)
- [不是每个 Query 都需要一份独立的 KV](chapters/28-attention-alternatives.md)
- [模型拥有的参数，不等于一次计算的参数](chapters/29-moe.md)

## 第七卷：分布式训练

- [每张 GPU 看不同数据，但更新同一个模型](chapters/30-data-parallel.md)
- [一个矩阵，几张 GPU 共同相乘](chapters/31-tensor-parallel.md)
- [不是每张 GPU 都必须执行每一层](chapters/32-pipeline-parallel.md)
- [没在计算的参数，不必一直留在每张卡](chapters/33-zero-fsdp.md)

## 第八卷：Scaling Laws 与预算

- [先决定花多少算力，再决定模型多大](chapters/34-compute-budget.md)
- [模型越大，未必是同一笔预算下最好的模型](chapters/35-scaling-laws.md)
- [别先开大炉，先用小实验画出曲线](chapters/36-scaling-experiments.md)

## 第九卷：推理系统

- [已经算过的历史，为什么还要再算？](chapters/37-kv-cache.md)
- [生成第一个 Token 与生成下一个 Token 是两类负载](chapters/38-inference-scheduling.md)
- [四位权重不是四位浮点运算](chapters/39-quantization.md)
- [让小模型猜，大模型批量验算](chapters/40-speculative-decoding.md)

## 第十卷：数据工程与评估

- [Token 不是词，而是我们训练出来的字节序列](chapters/41-bpe-tokenizer.md)
- [网页不是语料，重复文本也不是新知识](chapters/42-data-cleaning.md)
- [一千亿个 Token 也可能是错误的配方](chapters/43-data-mixing.md)
- [Loss 下降，不等于任务已经解决](chapters/44-evaluation.md)

## 第十一卷：后训练与完整工程

- [预训练会续写，指令训练让它学会回答](chapters/45-sft.md)
- [答案不唯一，那就学习什么样的答案更好](chapters/46-reward-rlhf.md)
- [优化策略时，别一次跳出旧策略的分布](chapters/47-ppo.md)
- [直接优化偏好，不必先训练一个奖励网络](chapters/48-dpo.md)
- [让模型多试几次，再奖励真正通过验证的轨迹](chapters/49-grpo-rlvr.md)
- [把所有接口接起来，才叫训练系统](chapters/50-training-system.md)

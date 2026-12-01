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
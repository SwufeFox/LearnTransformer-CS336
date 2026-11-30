# 类型化 CS336

用 Java 21 的强类型接口把 Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 重讲一遍。
Python 版课程关心的是「跑得起来」，这里关心的是「类型上说不说得通」：一次一个核心概念，先定义类型，再谈实现。

这是 [`@swufefox/ak-blog`](https://github.com/SwufeFox/ak-blog) 的**内容仓库**，不含模板源码，也不需要 `package.json`。

## 结构

```text
posts/
  cs336-01-language-model.md    # 第一课：定义语言模型
  cs336-02-bigram.md            # 第二课：HashMap + 计数的 Bigram 模型
  cs336-03-embedding.md         # 第三课：向量、距离、点积与查找表
  cs336-04-linear-layer.md      # 第四课：线性层、矩阵乘法与仿射变换的塌缩
  cs336-05-activation.md        # 第五课：ReLU、SiLU 与 MLP
  cs336-06-loss.md              # 第六课：NLL、交叉熵与暴力试探的成本
  cs336-07-gradient.md          # 第七课：数值微分与梯度下降
  cs336-08-autograd.md          # 第八课：链式法则与手写自动微分
  cs336-09-tensor.md            # 第九课：Tensor、Shape 与 Stride
  cs336-10-tensor-ops.md        # 第十课：reshape / transpose / broadcast / matmul
  cs336-11-self-attention.md    # 第十一课：点积评分、softmax 与第一个 Self-Attention
  cs336-12-qkv.md               # 第十二课：Q/K/V 职责分离与 Scaled Dot-Product
  cs336-13-multi-head.md        # 第十三课：多头注意力与平方级显存
  cs336-14-rope.md              # 第十四课：位置编码与 RoPE
  cs336-15-rmsnorm.md           # 第十五课：数值尺度、RMSNorm 与 LayerNorm
  cs336-16-residual.md          # 第十六课：残差连接、残差流与 Pre/Post-Norm
  cs336-17-swiglu.md            # 第十七课：GLU、SwiGLU 与 FFN 的参数占比
  cs336-18-lm-head.md           # 第十八课：LM Head、Weight Tying 与完整模型
  cs336-19-teacher-forcing.md   # 第十九课：Teacher Forcing、错位目标与 Batch
  cs336-20-optimizer.md         # 第二十课：SGD / Momentum / Adam / AdamW 与训练显存
  cs336-21-schedule.md          # 第二十一课：Warmup、Cosine Decay 与梯度裁剪
  cs336-22-gradient-accumulation.md  # 第二十二课：三种 BatchSize 与梯度累积
  cs336-23-checkpointing.md     # 第二十三课：激活值检查点与重计算
  en/                           # 英文翻译（同名文件互为翻译，暂缺）
images/
  favicon.svg
site.json                       # 站点标题、简介、图标
```

文章正文支持 GFM、KaTeX 公式，以及模板自带的 `data` / `stats` / `mermaid` / `sketch` / `echarts` 围栏，
写法见 [docs/writing.md](https://github.com/SwufeFox/ak-blog/blob/main/docs/writing.md)。

## 构建

```sh
npx --yes @swufefox/ak-blog build --content . --out ./out
```

产物是纯静态文件（HTML / CSS / JS / 图片 / RSS），不需要 Node 服务。

部署到 Cloudflare Pages 时连接本仓库，设置：

| 设置 | 值 |
| --- | --- |
| Framework preset | None |
| Build command | `npx --yes @swufefox/ak-blog build --content . --out out` |
| Build output directory | `out` |
| 环境变量 | `NEXT_PUBLIC_SITE_URL=https://你的域名` |

`site.json` 里没有写 `url`，构建前用 `NEXT_PUBLIC_SITE_URL` 指定正式域名，canonical、RSS 和 sitemap 都读它。

## 系列进度

| 课 | 主题 | 状态 |
| --- | --- | --- |
| 01 | 定义语言模型：类型签名与概率分布 | 已发布 |
| 02 | 只用 `HashMap` 的 Bigram：训练就是数数，以及它为什么不够 | 已发布 |
| 03 | 向量、距离、点积，以及 Embedding 只是一张查找表 | 已发布 |
| 04 | 线性层：矩阵乘法为什么是计算主体，以及堆叠为什么白搭 | 已发布 |
| 05 | 激活函数：两个 ReLU 拼出 V 形，以及 ReLU 为什么会死 | 已发布 |
| 06 | 损失函数：为什么偏偏是对数，而不是平方 | 已发布 |
| 07 | 导数、梯度与梯度下降：−36 是什么意思 | 已发布 |
| 08 | 链式法则与计算图：为什么是 `+=` 而不是 `=` | 已发布 |
| 09 | 张量只是一个数组加一组 stride，以及把 Shape 写进类型 | 已发布 |
| 10 | 改形状不搬数据：四种张量运算与 171.8 亿次浮点 | 已发布 |
| 11 | 一个向量两个职责：加权聚合、softmax 与因果约束 | 已发布 |
| 12 | Q、K、V：把「值得读」和「读什么」拆开，以及为什么要除以 √d | 已发布 |
| 13 | 多头注意力：参数量不变，Attention Score 按平方吃显存 | 已发布 |
| 14 | 位置编码：让点积只看得见相对距离（RoPE） | 已发布 |
| 15 | RMSNorm：稳定尺度，不必把均值归零 | 已发布 |
| 16 | 残差连接：每层只该产生一个增量 | 已发布 |
| 17 | SwiGLU：三块权重换一个乘法，FFN 占掉 66.8% 参数 | 已发布 |
| 18 | LM Head 与 Weight Tying：输入和输出共享同一张表 | 已发布 |
| 19 | Teacher Forcing：错开一位就是监督信号，Causal Mask 保证不泄漏 | 已发布 |
| 20 | 优化器：梯度大不代表该跳得远，训练显存是权重的八倍 | 已发布 |
| 21 | 训练稳定性：学习率曲线、按范数裁剪，以及六种「练炸了」 | 已发布 |
| 22 | 梯度累积：`step()` 的位置比数学更关键 | 已发布 |
| 23 | 激活值检查点：用 33% 的 FLOPs 换 77% 的激活显存 | 已发布 |
| 24 | 浮点数与混合精度：FP16、BF16、FP8 | 草稿 |

## 许可

文章 CC BY-NC-SA 4.0；代码示例 MIT。

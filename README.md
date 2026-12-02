# 用强类型 Java 重讲 CS336

把 Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 从头讲一遍，但换一种语言：
课程默认用 Python 和 PyTorch，这里统一用 **Java 21** —— 强类型接口、`record`、不可变数据结构，让编译器替我们盯着形状和单位。

这是 [`@swufefox/ak-book`](https://github.com/SwufeFox/ak-book) 的**内容仓库**，不含模板源码，也不需要 `package.json`。

## 结构

```text
SUMMARY.md              # 十一卷、五十章的目录
book.json               # 书名、副标题、版本、简介
chapters/
  00-…                  # 章节目录（本仓库从 01 开始）
  01-language-model.md
  …
  50-training-system.md
images/
  favicon.svg
```

章节只需要 front matter 里的 `title`，章节号由 `SUMMARY.md` 的顺序自动生成；正文用 `##` 分节、`###` 分子节。
正文支持 GFM、KaTeX 公式，以及模板自带的 `data` / `stats` / `sketch` / `mermaid` / `echarts` 围栏，
写法见 [docs/writing.md](https://github.com/SwufeFox/ak-book/blob/main/docs/writing.md)。

## 构建

```sh
npx --yes @swufefox/ak-book build --content . --out ./out
```

产物是纯静态文件（HTML / CSS / JS / 图片 / sitemap），不需要 Node 服务。

部署到 Cloudflare Pages 时连接本仓库，设置：

| 设置 | 值 |
| --- | --- |
| Framework preset | None |
| Build command | `npx --yes @swufefox/ak-book build --content . --out out` |
| Build output directory | `out` |
| 环境变量 | `NEXT_PUBLIC_SITE_URL=https://你的域名` |

`book.json` 里没有写 `url`，构建前用 `NEXT_PUBLIC_SITE_URL` 指定正式域名，canonical、sitemap 和社交卡片都读它。

## 目录

| 卷 | 章节 | 主题 |
| --- | --- | --- |
| 第一卷 | 01–02 | 语言模型的类型签名，以及一个只用 `HashMap` 的 n-gram 模型 |
| 第二卷 | 03–05 | Embedding、线性层、激活函数 |
| 第三卷 | 06–08 | 损失函数、导数与梯度、手写自动微分 |
| 第四卷 | 09–14 | 张量与 stride、四种张量运算、自注意力、QKV、多头、RoPE |
| 第五卷 | 15–23 | RMSNorm、残差、SwiGLU、LM Head、Teacher Forcing、优化器、调度、梯度累积、检查点 |
| 第六卷 | 24–29 | 混合精度、Roofline、GPU/Triton、FlashAttention、注意力变体、MoE |
| 第七卷 | 30–33 | DP、TP、PP、ZeRO/FSDP 与通信、状态分片 |
| 第八卷 | 34–36 | 计算预算、Chinchilla、IsoFLOP 实验与 Scaling Law 拟合 |
| 第九卷 | 37–40 | KV Cache、动态批处理、量化、Speculative Decoding |
| 第十卷 | 41–44 | Byte-level BPE、网页清洗、MinHash、数据配比、评估与消融 |
| 第十一卷 | 45–50 | Mid-training、SFT/LoRA、奖励模型、PPO、DPO、GRPO/RLVR、完整工程与多模态扩展 |

## 课程覆盖

本书依照 [Stanford CS336 2026](https://cs336.stanford.edu/) 的主要主题自行组织，并非官方课次、讲义译本或可直接提交的作业答案。

| 官方作业主题 | 本书相关章节 |
| --- | --- |
| Basics | 01–22、41 |
| Systems | 23–33 |
| Scaling | 34–36、44 |
| Data | 41–44 |
| Alignment and Reasoning RL | 45–49 |

推理系统见 37–40；完整工程和多模态扩展见 50。

## 约定

- 接口和代码片段用于逐步推导，通常省略构造器、批量适配和完整张量后端；并不是一套已编译、已测试的 Java 训练框架。涉及真实 Triton 或 GPU 后端时，会明确区分设备代码与 Java 教学规格。
- 代码块标注 `title="cs336/X.java"`，表示这一段在书里对应的文件。
- 图一律用 `sketch` / `mermaid` / `echarts` 现画，不依赖外部图片。

## 许可

正文 CC BY-NC-SA 4.0；代码示例 MIT。

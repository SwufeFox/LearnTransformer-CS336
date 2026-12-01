# 用强类型 Java 重讲 CS336

把 Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 从头讲一遍，但换一种语言：
课程默认用 Python 和 PyTorch，这里统一用 **Java 21** —— 强类型接口、`record`、不可变数据结构，让编译器替我们盯着形状和单位。

二十三个章节，一次只推进一个核心概念。公式只在真的需要时出现。

这是 [`@swufefox/ak-book`](https://github.com/SwufeFox/ak-book) 的**内容仓库**，不含模板源码，也不需要 `package.json`。

## 结构

```text
SUMMARY.md              # 五卷、二十三章的目录
book.json               # 书名、副标题、版本、简介
chapters/
  00-…                  # 章节目录（本仓库从 01 开始）
  01-language-model.md
  …
  23-checkpointing.md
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

## 约定

- 所有接口都是教学用的最小形状，省略了构造器、批量适配和完整张量后端。
- 代码块标注 `title="cs336/X.java"`，表示这一段在书里对应的文件。
- 图一律用 `sketch` / `mermaid` / `echarts` 现画，不依赖外部图片。

## 许可

正文 CC BY-NC-SA 4.0；代码示例 MIT。
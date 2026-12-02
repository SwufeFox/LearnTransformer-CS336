---
title: '网页不是语料，重复文本也不是新知识'
subtitle: 'Common Crawl、质量过滤与 MinHash 去重'
description: '从原始网页记录建立可追溯的数据清洗流水线，推导 Jaccard、MinHash、LSH 与评测集防泄漏控制。'
---

上一章我们解决了「怎么把文本切分成 Token」。但在真正开训之前，还有一道决定模型上限的关卡：文本从哪里来？

原始互联网抓取数据里塞满了导航菜单、版权页脚、广告模板、机器生成的垃圾页面、跨站重复转载、个人隐私信息以及损坏的编码。盲目堆高原始字节数，并不等于增加了有效的训练信号——很多时候，它只是在让模型反复背诵网页模板。

## 42.1 每个 Document 都应保留来源

数据工程的第一条原则，就是别把语料看成一坨匿名的大文本文件。从入库第一刻起，每份文档都应当带着可追溯的身份与来源元数据：

```java title="cs336/Document.java"
public record DocumentId(String value) {
}

public record RawDocument(
        DocumentId id,
        String sourceUrl,
        Instant fetchedAt,
        byte[] payload,
        String contentType) {
}

public record TextDocument(
        DocumentId id,
        String text,
        String sourceUrl,
        String language,
        String sourceHash) {
}
```

以常用的 Common Crawl 为例：原始 **WARC** 记录保留了完整的抓取请求、HTTP 响应头与原始载荷，而衍生格式 **WET** 则提供了预先抽取好的纯文本。如果选择自己解析 WARC，必须妥善处理压缩流、记录边界、声明编码与 HTTP 内容类型，绝不能粗暴地把文件里的全部字节直接当成 UTF-8 文本读取。

同样重要的是合规与授权边界：在流水线最前端就要确认数据来源、使用许可、协议限制与隐私脱敏要求——互联网上「公开可访问」，并不等于所有内容都能无条件拿来训练模型。

## 42.2 流水线必须显式记录拒绝原因

清洗流水线不是静默丢弃数据的黑盒。每条文档穿过过滤器时，应当给出明确的带类型的裁决结果，把「为什么被丢弃」记录在案：

```java title="cs336/FilterDecision.java"
public enum RejectReason {
    UNSUPPORTED_FORMAT,
    EMPTY_TEXT,
    WRONG_LANGUAGE,
    LOW_QUALITY,
    DUPLICATE,
    SENSITIVE_CONTENT,
    DISALLOWED_SOURCE,
    EVAL_CONTAMINATION
}

public sealed interface FilterDecision permits Keep, Reject {
}

record Keep(TextDocument document) implements FilterDecision {
}

record Reject(DocumentId id, RejectReason reason, String detail) implements FilterDecision {
}
```

把整条清洗管线串起来，每一步都只做职责明确的一件事：

```mermaid title="可追溯数据管线"
flowchart TD
  A["原始 WARC/WET 或授权数据"] --> B["抽取正文 / 编码校验"]
  B --> C["语言、长度与质量过滤"]
  C --> D["隐私、来源与政策处理"]
  D --> E["精确和近似去重"]
  E --> F["去污染、拆分、Tokenize"]
  F --> G["训练 shard + manifest"]
```

工程上，过滤阶段不能只看最后留下了多少字节。必须同时统计每条规则淘汰掉的文档比例与 Token 比例，并定期人工抽样检查**误删**（好文章被错杀）和**漏删**（垃圾内容混过去）。另外，网页里反复出现的页眉、侧边栏和导航模板最好在正文抽取阶段就剥离干净——否则大量不同文章会因为共享同一套网站模板，在后续去重阶段被错误地判成彼此相似。

## 42.3 Exact Dedup

去掉明显垃圾内容后，先做成本最低的**精确去重（Exact Deduplication）**：对标准化后的文本计算内容哈希，一旦命中已见过的摘要就淘汰：

```java
String normalized = normalizeForDedup(doc.text());
String hash = sha256Utf8(normalized);
if (!seenHashes.add(hash)) {
    reject(doc, RejectReason.DUPLICATE);
}
```

这里藏着一个很容易伤及训练质量的细节：**用来算去重哈希的 `normalized` 文本，未必适合拿来直接喂给模型训练**。例如把连续空格和换行符折叠成一个空格，能有效抓出排版微调过的重复网页；但如果把这套规则直接作用在源代码训练文本上，就会把 Python 赖以生存的缩进结构彻底毁掉。稳妥的做法是保留一份原汁原味的训练正文，另开一个独立的规范化视图专门用于去重计算；而在极严谨的场景下，哈希碰撞后还应复核原文是否真的相等。

然而精确哈希也有死穴：哪怕两篇转载文章仅仅相差一个标点或站名后缀，SHA-256 也会变得面目全非。我们需要一种能度量「大致相同」的近似相似度。

## 42.4 Shingle 与 Jaccard

为了比较两篇文档的局部重叠程度，先把文本切成连续 `k` 个词（或字符/字节）组成的滑动窗口片段，称为 **Shingle**（即 k-gram）：

```java title="cs336/Shingler.java"
Set<List<String>> shingles(List<String> words, int k) {
    Set<List<String>> result = new HashSet<>();
    for (int i = 0; i + k <= words.size(); i++) {
        result.add(List.copyOf(words.subList(i, i + k)));
    }
    return result;
}
```

这段实现假定 `k > 0` 且分词规则固定；工程中也常直接使用字符或字节 n-gram，但无论选哪种粒度，都必须对不足 `k` 个单元的极短文本做专门处理。

把每篇文档表示成它的 Shingle 集合后，两篇文档的重合度就可以用 **Jaccard 相似度** 量化——交集大小除以并集大小：

```java
double jaccard(Set<?> a, Set<?> b) {
    Set<Object> intersection = new HashSet<>(a);
    intersection.retainAll(b);
    long union = (long) a.size() + b.size() - intersection.size();
    return union == 0 ? 1.0 : (double) intersection.size() / union;
}
```

拿一个极简集合验算一下：`A = {a, b, c, d}`、`B = {b, c, d, e}`，交集 `{b, c, d}` 大小是 `3`，并集大小是 `5`，于是 `Jaccard = 3 / 5 = 0.6`。

注意代码里 `union == 0` 返回 `1.0` 这个分支：如果把一堆根本切不出有效 Shingle 的超短文本直接送去算 Jaccard，它们的空集合之间全都会算出 `1.0`，被当成完全重复全部删掉。因此必须在候选生成阶段就把没有有效 Shingle 的短文档排除在外。

## 42.5 为什么 MinHash 有用？

Jaccard 很直观，但全量文本动辄上百万甚至几十亿篇，拿集合直接两两求交集根本算不过来。**MinHash** 用一个极小的定长签名（Signature）就能无偏估计任意两篇文档的 Jaccard 相似度。

它的核心直觉只有一步：想象把全集里的所有 Shingle 做一次完全均匀的随机打乱排列，然后记下集合 `A` 在这个排列里排最靠前的元素 `min(A)`，以及集合 `B` 排最靠前的元素 `min(B)`。

什么时候 `min(A)` 和 `min(B)` 会恰好是同一个元素？当且仅当并集 `A ∪ B` 中排第一的那个元素，正好落在了交集 `A ∩ B` 里面！既然全排列是均匀随机的，并集里每个元素抢到第一名的概率都完全相等，因此两者碰撞的概率**正好就等于 `|A ∩ B| / |A ∪ B| = Jaccard(A, B)`**。

重复做 `k` 次独立随机排列，比较两个定长签名在对应位置相等的比例，就能以固定内存开销估计相似度：

```java title="cs336/MinHash.java"
long[] signature(Set<Long> shingleHashes, long[] seeds) {
    if (shingleHashes.isEmpty()) {
        throw new IllegalArgumentException();
    }
    long[] sig = new long[seeds.length];
    Arrays.fill(sig, -1L); // 最大无符号 long
    for (long shingle : shingleHashes) {
        for (int i = 0; i < seeds.length; i++) {
            long hash = mix64(shingle ^ seeds[i]);
            if (Long.compareUnsigned(hash, sig[i]) < 0) {
                sig[i] = hash;
            }
        }
    }
    return sig;
}
```

注意代码里的两个 Java 位运算细节：`Arrays.fill(sig, -1L)` 填的是无符号 64 位最大值 `0xFFFF_FFFF_FFFF_FFFF`，因此后面比较大小时必须调用 `Long.compareUnsigned`，而不能用普通的 `<`（否则负数会被当成最小）。

同时要记住理论和工程之间的边界：理想证明依赖真正的随机置换，上面代码是用带不同 `seeds` 的 64 位混合哈希近似的，其实际碰撞和独立性取决于哈希族 `mix64` 的质量；签名长度越长，估计方差越小。另外，绝对不要图省事拿 Java 默认的对象内存哈希作为持久化的签名，它在不同进程间根本不可复现。

## 42.6 LSH：避免全量两两比较

MinHash 把每篇文档压缩成了几百字节的签名数组，但如果有 100 万篇文档，两两组合依然有接近 `5e11` 对——哪怕每对只比一次数组，依然是天文数字。

**LSH（Locality-Sensitive Hashing，局部敏感哈希）** 用「分带（Banding）」技巧把复杂度压了下来：把每条 MinHash 签名切分成 `b` 个 `band`，每个 `band` 包含 `r` 行。只要两篇文档在**任意一个** `band` 里的这 `r` 个哈希值完全一样，它们就会被放进同一个倒排桶，作为候选对送去做精确复核：

```java
record BandKey(int band, List<Long> hashes) {
}

Map<BandKey, List<DocumentId>> invertedIndex = new HashMap<>();
```

在理想独立条件下，真实 Jaccard 相似度为 `s` 的两篇文档，至少在一个 `band` 碰撞并成为候选对的概率为 `1 - (1 - s^r)^b`：

```java
double candidateProbability(double similarity, int bands, int rows) {
    return 1 - Math.pow(1 - Math.pow(similarity, rows), bands);
}
```

代入一组典型参数 `16 bands × 8 rows`（对应 128 维 MinHash 签名），可以看到一条陡峭的 S 型过滤曲线——低相似度文档几乎不会碰撞，高相似度文档则大概率被捞出来：

```data title="16 bands × 8 rows 的候选概率（理想化）"
Jaccard | 候选概率
0.2 | 0.00004096
0.5 | 0.0607
0.8 | 0.9470
1.0 | 1.0
```

在真实大规模流水线上跑 LSH 时，还有三个坑必须提前防住：

- **候选对必须精确复核**：LSH 既会有漏召（真相似但没撞桶），也会有误召（不相似偶然撞桶），撞进同一个桶只是触发候选，绝不能跳过复核直接删文档。
- **防范热门 Bucket 爆炸**：如果大量网页包含同一段未抽干净的版权模板或错误页提示，几万篇文档会同时挤进同一个 `BandKey` 桶里，产生平方级配对爆炸。工程上必须监控超大 Bucket 的规模并设置计算预算上限。
- **慎用连通分量合并**：去重簇内部一般按事先声明的来源可信度、文本质量或时间戳挑选保留代表。但相似关系并不具备严格的数学传递性（`A` 像 `B`、`B` 像 `C`，不代表 `A` 像 `C`），直接按图连通分量一锅端，很容易通过链式传导把完全无关的文档过度去重。

## 42.7 防止 Evaluation Contamination

去重和数据集切分的先后顺序，直接关系到你的评测分数到底是不是真实的。

绝对不能先把原始文档随机切分成训练集和验证集，再各自去重——那样同一篇文章的两个略微改写过的版本，极可能分别钻进训练集和验证集，造成模型在验证集上「背出原题」。正确的顺序是：**先跨来源、跨拆分全局聚类去重，然后再以去重簇为单位整体划入 Train / Validation / Test**：

```java
record DatasetSplit(
        Set<DocumentId> train,
        Set<DocumentId> validation,
        Set<DocumentId> test) {
}
```

针对基准评测集的防泄漏（Decontamination），通常会组合使用精确 n-gram 重合检测、题目/答案文本匹配、近似重复过滤以及来源域名隔离。需要注意的是，只删掉字面完全一致的字符串，并不足以保证语义上彻底没有泄漏；判定阈值应当通过人工抽样审计来定。同时切记：绝不能拿着公开评测集去反复调试训练集的过滤规则，回头又把这组评测成绩当作无偏的独立泛化证据。

## 42.8 保存过滤后的 manifest

所有清洗、去重、去污染步骤跑完并切分成训练 shard 后，最后一步是为每个产物落盘一份不可变的清单（Manifest）：

```java
record ShardManifest(
        String path,
        String sha256,
        long documents,
        long tokens,
        String extractionVersion,
        String filterVersion,
        String tokenizerHash) {
}
```

每个阶段都要同步保存保留与丢弃计数、规则版本号、拒绝原因分布与抽样审计报告（同时注意不要在日志或清单里留存不必要的敏感原文）。这样做看似繁琐，却能给你最关键的工程确定性：几个月后训练 Loss 突然出现诡异波动时，你能精确回溯到当初喂给模型的到底是哪一版代码、哪一版过滤规则洗出来的哪一个 shard，而不必对着一个早已面目全非的网页重新抓取。

参考 [Common Crawl 数据文档](https://commoncrawl.org/get-started)、[CS336 数据作业](https://cs336.stanford.edu/)。

下一章：把脏数据和重复数据都洗干净之后，我们手里有了网页、代码、数学、百科等好几个干净的语料池。但「好数据」该按什么比例混进同一个 Batch 里训练，本身又是一门容易踩坑的学问。

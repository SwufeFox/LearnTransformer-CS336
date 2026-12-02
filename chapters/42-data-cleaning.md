---
title: '网页不是语料，重复文本也不是新知识'
subtitle: 'Common Crawl、质量过滤与 MinHash 去重'
description: '从网页记录建立可追溯数据流水线，推导 Jaccard、MinHash、LSH 和训练集泄漏控制。'
---

我们已经能够把文本变成 Token。但原始互联网数据包含导航菜单、模板、广告、机器生成页面、重复转载、隐私信息和格式错误。增加原始字节数不一定增加有效训练信号。

## 42.1 每个 Document 都应保留来源

```java title="cs336/Document.java"
public record DocumentId(String value) {}
public record RawDocument(DocumentId id,String sourceUrl,
    Instant fetchedAt,byte[] payload,String contentType) {}
public record TextDocument(DocumentId id,String text,String sourceUrl,
    String language,String sourceHash) {}
```

Common Crawl 的 WARC 记录可以包含抓取请求、响应和元数据；WET 等衍生格式提供抽取后的文本。若自行解析 WARC，要正确处理压缩、记录边界、编码与 HTTP 内容，而不是直接将文件所有字节当 UTF-8 文本。

应先确认数据来源、使用授权、许可和隐私处理要求。公开可访问不等于所有内容都可无条件用于训练。

## 42.2 流水线必须显式记录拒绝原因

```java title="cs336/FilterDecision.java"
public enum RejectReason {
    UNSUPPORTED_FORMAT, EMPTY_TEXT, WRONG_LANGUAGE,
    LOW_QUALITY, DUPLICATE, SENSITIVE_CONTENT,
    DISALLOWED_SOURCE, EVAL_CONTAMINATION
}
public sealed interface FilterDecision permits Keep, Reject {}
record Keep(TextDocument document) implements FilterDecision {}
record Reject(DocumentId id,RejectReason reason,String detail) implements FilterDecision {}
```

```mermaid title="可追溯数据管线"
flowchart TD
  A["原始 WARC/WET 或授权数据"] --> B["抽取正文 / 编码校验"]
  B --> C["语言、长度与质量过滤"]
  C --> D["隐私、来源与政策处理"]
  D --> E["精确和近似去重"]
  E --> F["去污染、拆分、Tokenize"]
  F --> G["训练 shard + manifest"]
```

过滤不应只输出保留文本；同时统计每个规则丢弃的文档和 Token 比例，并抽样检查误删与漏删。网页模板中的反复导航内容可以在正文抽取阶段删除，避免它们主导后续相似度。

## 42.3 Exact Dedup

标准化后对文本计算内容 hash，可以去除完全重复的记录。

```java
String normalized = normalizeForDedup(doc.text());
String hash = sha256Utf8(normalized);
if (!seenHashes.add(hash)) reject(doc,RejectReason.DUPLICATE);
```

注意用于去重的规范化文本不一定等于实际训练文本。例如折叠空格可能适合判定重复，却不适合改变代码缩进。最好保存原始训练内容和独立去重视图。哈希碰撞风险虽小，在严格场景还应复核文本。

但文章只修改一个字，hash 就完全变化。我们需要一种近似相似度。

## 42.4 Shingle 与 Jaccard

```java title="cs336/Shingler.java"
Set<List<String>> shingles(List<String> words,int k) {
    Set<List<String>> result = new HashSet<>();
    for (int i=0;i+k<=words.size();i++)
        result.add(List.copyOf(words.subList(i,i+k)));
    return result;
}
```

这里假定 k>0，分词规则固定；也可使用字符或字节 n-gram。短文不足 k 个单元时要单独处理。两个文档的 shingle 集合越重叠，Jaccard 越高。

```java
double jaccard(Set<?> a,Set<?> b) {
    Set<Object> intersection = new HashSet<>(a);
    intersection.retainAll(b);
    long union = (long)a.size()+b.size()-intersection.size();
    return union==0 ? 1.0 : (double)intersection.size()/union;
}
```

A={a,b,c,d}、B={b,c,d,e}，交集 3，合集 5，Jaccard=0.6。空集合的约定不能让所有短文误判为重复，应在候选策略中排除无有效 shingle 的文档。

## 42.5 为什么 MinHash 有用？

假设为全集元素随机排列，并取每个集合中排名最小的元素。如果这个最小元素属于交集，则两个集合的最小值相同。最小元素在并集中均匀分布，因此碰撞概率正好等于 Jaccard。

重复 k 次独立随机排列，比较 signature 相等比例，就可以估计相似度。

```java title="cs336/MinHash.java"
long[] signature(Set<Long> shingleHashes,long[] seeds) {
    if (shingleHashes.isEmpty()) throw new IllegalArgumentException();
    long[] sig = new long[seeds.length];
    Arrays.fill(sig,-1L); // 最大无符号 long
    for (long shingle : shingleHashes) {
        for (int i=0;i<seeds.length;i++) {
            long hash = mix64(shingle ^ seeds[i]);
            if (Long.compareUnsigned(hash,sig[i])<0) sig[i]=hash;
        }
    }
    return sig;
}
```

理想证明使用随机置换；上面以 seeded hash 近似，实际碰撞与独立性取决于哈希族。signature 长度越大估计误差通常越小。不要使用 Java 默认对象 identity hash 作为持久 signature。

## 42.6 LSH：避免全量两两比较

一百万文档，两两精确比较约 5e11 对。可以将每个 MinHash signature 分成 b 个 band，每个 band r 行。若任意一个 band 完全相同，则将这对文档送去精确复核。

```java
record BandKey(int band,List<Long> hashes) {}
Map<BandKey,List<DocumentId>> invertedIndex = new HashMap<>();
```

理想独立条件下，相似度为 s 的两文档成为候选的概率为 `1 - (1 - s^r)^b`。

```java
double candidateProbability(double similarity,int bands,int rows) {
    return 1-Math.pow(1-Math.pow(similarity,rows),bands);
}
```

```data title="16 bands × 8 rows 的候选概率（理想化）"
Jaccard | 候选概率
0.2 | 0.00004096
0.5 | 0.0607
0.8 | 0.9470
1.0 | 1.0
```

LSH 有漏召和误召，候选仍需复核。超大热门 bucket 可能产生组合爆炸，需要监控模板、bucket 大小和计算预算。重复簇中按事先定义的来源可信度、质量、时间等选择代表；相似关系不具严格传递性，连通分量可能通过链式合并产生过度去重。

## 42.7 防止 Evaluation Contamination

不要先随机拆分文档再去重，否则同一文章的两个版本可能分别进入训练与验证。先进行跨来源和跨拆分的重复簇处理，然后按簇切分。

```java
record DatasetSplit(Set<DocumentId> train,Set<DocumentId> validation,
                    Set<DocumentId> test) {}
```

评测数据可使用精确 n-gram、题目/答案匹配、近似重复及来源隔离等方法检查泄漏。仅删除完整相同字符串不能保证语义级无污染；阈值应通过抽样审计确定。不能把评测集用于不断调训练过滤规则，再把该评测成绩当作独立测试证据。

## 42.8 保存过滤后的 manifest

```java
record ShardManifest(String path,String sha256,long documents,long tokens,
    String extractionVersion,String filterVersion,String tokenizerHash) {}
```

每一阶段保存计数、版本、拒绝原因与抽样报告。在不保留不必要敏感内容的前提下保持来源可追溯。这样任何一个异常训练结果都可以回到确切的数据版本，而不是重新下载一个已经发生变化的网站。

参考 [Common Crawl 数据文档](https://commoncrawl.org/get-started)、[CS336 数据作业](https://cs336.stanford.edu/)。下一章：去除坏数据之后，还要决定什么样的好数据应该占多少比例。

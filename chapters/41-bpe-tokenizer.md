---
title: 'Token 不是词，而是我们训练出来的字节序列'
subtitle: 'Byte-level BPE 的完整算法'
description: '从 UTF-8 字节出发实现 pair 统计、确定性合并、编码与解码，理解 tokenizer 的资源与质量权衡。'
---

第一章直接假设了 `tokenize()` 存在。现在把这个黑盒拆掉。Tokenizer 不仅决定如何读取文本，也决定模型的词表、上下文粒度和每次训练需要处理多少 Token。

## 41.1 不要直接拿 Java char 当字符

Java `char` 是一个 UTF-16 code unit，Unicode 补充平面中的字符可能由两个 `char` 表示。Byte-level BPE 使用 UTF-8 字节作为初始字母表。

```java title="cs336/ByteAlphabet.java"
import java.nio.charset.StandardCharsets;

static int[] bytesToIds(String text) {
    byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
    int[] result = new int[bytes.length];
    for (int i=0;i<bytes.length;i++) {
        result[i] = Byte.toUnsignedInt(bytes[i]);
    }
    return result;
}
```

初始 ID 为 0…255。一个中文字符通常有三个 UTF-8 字节，某些 emoji 有四个。BPE 合并的是字节序列，不必保证每个 Token 都对应一个完整 Unicode 字符。解码必须先拼接所有字节，再做 UTF-8 解码。

## 41.2 训练数据与 Pair

```java title="cs336/BpeTypes.java"
record Pair(int left,int right) {}
record Merge(Pair pair,int tokenId) {}
record Pretoken(List<Integer> tokens,long count) {
    public Pretoken {
        tokens = List.copyOf(tokens);
        if (count<=0) throw new IllegalArgumentException();
    }
}
```

实际 byte-level BPE 常先用正则将文本分成 pre-token，限制跨某些空格、标点或特殊 Token 边界的合并。相同 pre-token 可以聚合计数，以免重复扫描同样的序列。训练与编码必须使用相同的正则规则，不能将 Java 与 Python 的 Unicode 正则差异视为无关细节。

## 41.3 统计相邻 Pair 的频率

```java title="cs336/PairCounting.java"
static Map<Pair,Long> countPairs(List<Pretoken> corpus) {
    Map<Pair,Long> counts = new HashMap<>();
    for (Pretoken word : corpus) {
        List<Integer> ids = word.tokens();
        for (int i=0;i+1<ids.size();i++) {
            Pair pair = new Pair(ids.get(i),ids.get(i+1));
            counts.merge(pair,word.count(),Math::addExact);
        }
    }
    return counts;
}
```

考虑 `low` 出现 3 次，`lower` 出现 2 次。Pair `(l,o)` 与 `(o,w)` 都出现 5 次。存在并列时必须明确规则，不能依赖 HashMap 的遍历顺序，否则同一语料可能训练出不同词表。这里使用频率最高优先，再按 ID 字典序；若要对齐特定课程测试，应使用该测试要求的字节序 tie-break。

## 41.4 执行一次合并

```java title="cs336/MergePair.java"
static List<Integer> mergePair(List<Integer> ids,Pair pair,int newId) {
    List<Integer> out = new ArrayList<>();
    for (int i=0;i<ids.size();) {
        if (i+1<ids.size() && ids.get(i)==pair.left()
            && ids.get(i+1)==pair.right()) {
            out.add(newId); i+=2;
        } else {
            out.add(ids.get(i)); i++;
        }
    }
    return List.copyOf(out);
}
```

对于 `[a,a,a]` 合并 `(a,a)`，结果是 `[aa,a]`。两个相邻 Pair 的计数可以重叠，但实际替换必须非重叠、从左向右。不能把 Pair 频率直接当成替换数量。

## 41.5 完整训练循环

```java title="cs336/BpeTrainer.java"
static List<Merge> train(List<Pretoken> corpus,int mergeCount,int firstNewId) {
    List<Merge> merges = new ArrayList<>();
    Comparator<Map.Entry<Pair,Long>> order =
        Comparator.<Map.Entry<Pair,Long>>comparingLong(Map.Entry::getValue)
            .thenComparingInt(e -> e.getKey().left())
            .thenComparingInt(e -> e.getKey().right());

    for (int i=0;i<mergeCount;i++) {
        var best = countPairs(corpus).entrySet().stream().max(order);
        if (best.isEmpty()) break;
        Pair pair = best.get().getKey();
        int newId = Math.addExact(firstNewId,i);
        merges.add(new Merge(pair,newId));
        corpus = corpus.stream().map(p -> new Pretoken(
            mergePair(p.tokens(),pair,newId),p.count())).toList();
    }
    return List.copyOf(merges);
}
```

本实现每轮扫描全部 pre-token，容易验证但成本高。高效实现维护 `Pair -> affectedPretokens` 索引、频率表和可验证的优先队列。合并一条序列时，先扣除旧 Pair 贡献，再加上新 Pair 贡献；堆中旧记录可延迟删除，但弹出时必须核对当前计数与版本。

```mermaid title="BPE 训练的循环"
flowchart LR
  A["UTF-8 + pretokenize"] --> B["统计 Pair"]
  B --> C["选最高频 Pair"] --> D["创建新 Token"]
  D --> E["更新受影响序列与频率"] --> B
```

## 41.6 编码不是重新训练

训练得到的是有先后顺序的 merges。编码时，对新文本使用相同 pre-tokenizer，依照学习到的合并优先级执行替换。不能重新统计当前句子的最高频 Pair，也不能仅凭最长字节匹配代替 BPE。

```java title="cs336/BpeEncoder.java"
static List<Integer> encodePretoken(List<Integer> input,List<Merge> merges) {
    List<Integer> ids = List.copyOf(input);
    for (Merge m : merges) {
        ids = mergePair(ids,m.pair(),m.tokenId());
    }
    return ids;
}
```

按训练顺序扫描全部 merges 是朴素但清晰的实现。可用 Pair rank map 与局部堆只处理当前序列中存在的合并，从而避免对每个 pre-token 遍历整个词表。

## 41.7 构造词表并解码

每个新 Token 的字节表示是左右 Token 字节序列的拼接。初始 256 个 Token 每个对应一个字节。

```java
Map<Integer,byte[]> vocab = new HashMap<>();
for (int i=0;i<256;i++) vocab.put(i,new byte[]{(byte)i});
for (Merge m : merges) {
    vocab.put(m.tokenId(),concatBytes(
        vocab.get(m.pair().left()),vocab.get(m.pair().right())));
}
```

```java title="cs336/BpeDecoder.java"
String decode(List<Integer> ids,Map<Integer,byte[]> vocab) {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    for (int id : ids) {
        byte[] bytes = Objects.requireNonNull(vocab.get(id));
        out.writeBytes(bytes);
    }
    return out.toString(StandardCharsets.UTF_8);
}
```

对于合法 UTF-8 文本，encode→decode 应还原原始文本（假设输入是合法 Unicode、没有破坏性 normalization）。模型任意生成的 Token 组合未必是合法 UTF-8，服务端需指定错误替换或增量字节缓冲策略。BOS/EOS/PAD 等特殊 Token 使用独立保留 ID，不应被普通 BPE 合并跨越。

## 41.8 Tokenizer 怎么评估？

```java
record TokenizerMetrics(long utf8Bytes,long tokens,long vocabSize) {
    double bytesPerToken() { return (double)utf8Bytes/tokens; }
}
```

比较编码速度、bytes/token、各语言和领域的 Token 膨胀、特殊 Token 正确性、可逆性及词表参数成本。不同 tokenizer 的 NLL 或 perplexity 不能直接横比；可在相同原始文本上使用 bits per byte（总自然对数损失除以 ln(2) 和字节数）作为一种归一化比较，但仍需统一边界条件。

本章提供朴素 BPE 训练/编码的具体 Java 算法；完整可运行 tokenizer 还需要补齐 imports、`concatBytes`、pre-tokenizer 和特殊 Token 策略。参考 [CS336 Assignment 1](https://cs336.stanford.edu/)。

下一章：从原始网页得到真正可以训练的语料，而不是把网页 HTML 直接塞给模型。

---
title: 'Token 不是词，而是我们训练出来的字节序列'
subtitle: 'Byte-level BPE 的完整算法'
description: '从 UTF-8 字节出发实现 pair 统计、确定性合并、编码与解码，厘清正则边界、字节序细节与压缩率权衡。'
---

早在第一章，我们就直接假设存在一个 `tokenize()` 函数把文本变成 `TokenId` 序列。现在，是时候把这个黑盒彻底拆开了。

Tokenizer 远不止是个字符串切分工具：它直接决定了模型词表的大小、上下文窗口能装下多少实际信息，以及在同样一段文本上，模型前向和反向到底要处理多少个 Token。

## 41.1 不要直接拿 Java char 当字符

实现 Tokenizer 时，第一个容易踩的坑就是直接拿语言内置的字符类型下手。

在 Java 里，一个 `char` 其实是 16 位的 UTF-16 码元（Code Unit），并不是真正的「字符」。像不少生僻汉字或 Emoji 位于 Unicode 补充平面，单个字符就得拆成两个 `char`（代理对）来存；反过来，如果直接把全部十几万个 Unicode 码点当作初始词表，又会把词表撑得太大，还会留下大量低频长尾符号。

**Byte-level BPE（字节级字节对编码）** 选了一条极简而稳妥的路：先把任何文本编码成 UTF-8 字节流，用 `0..255` 这 256 个无符号字节值作为初始字母表——这样不管遇到什么语言、代码还是 Emoji，永远不会出现词表外未知字符（`<UNK>`）。

```java title="cs336/ByteAlphabet.java"
import java.nio.charset.StandardCharsets;

static int[] bytesToIds(String text) {
    byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
    int[] result = new int[bytes.length];
    for (int i = 0; i < bytes.length; i++) {
        result[i] = Byte.toUnsignedInt(bytes[i]);
    }
    return result;
}
```

注意这里特意调用了 `Byte.toUnsignedInt(bytes[i])`：Java 的 `byte` 是有符号类型（`-128..127`），如果不转成无符号整数，中文和 Emoji 对应的字节就会变成负数 ID，直接导致数组越界或词表查错。

在 UTF-8 编码下，一个常见汉字通常占 3 个字节，某些 Emoji 占 4 个字节。BPE 合并的对象是**字节序列**，它并不强求每一个 Token 都恰好对应一个完整的 Unicode 字符——一个高频汉字的前两个字节完全可能和别的字节拼成同一个 Token。因此，解码时绝不能「每拿到一个 Token 就转一次字符串」，必须先把所有字节拼接成完整字节流，最后统一做一次 UTF-8 解码。

## 41.2 训练数据与 Pair

在正式统计相邻字节对之前，先把训练阶段要用到的几个基础类型固定下来：

```java title="cs336/BpeTypes.java"
record Pair(int left, int right) {
}

record Merge(Pair pair, int tokenId) {
}

record Pretoken(List<Integer> tokens, long count) {

    public Pretoken {
        tokens = List.copyOf(tokens);
        if (count <= 0) {
            throw new IllegalArgumentException();
        }
    }
}
```

实际训练 Byte-level BPE 时，通常不会把一整篇文档揉成一条漫长的字节链直接合并，而是先用正则表达式把文本切分成一个个独立的 **pre-token**（预分词片段）。这样做的目的有两个：

- **守住语义边界**：限制合并不会跨越空格、标点符号或特殊控制符的边界，避免把「句末词 + 句号 + 换行符」硬生生捏成一个奇怪的 Token。
- **聚合计数加速**：切出 pre-token 后，相同的片段在语料里会出现成千上万次。我们可以直接按 `Pretoken` 的出现次数 `count` 聚合成一条记录，后续统计频率时就不用一遍遍重复扫描同一段序列。

这里有一个极其隐蔽的跨语言一致性陷阱：**训练和编码必须使用完全一致的 pre-tokenize 正则规则**。不要把 Java 与 Python 在 Unicode 字符类、换行符或边界匹配上的细微正则差异当作无关紧要的小事——只要切法差一点，编码出来的 Token 序列就会和训练分布对不上。

## 41.3 统计相邻 Pair 的频率

有了带权重的 `Pretoken` 列表，统计所有相邻 `Pair` 在整个语料里的总出现次数就非常直接了：

```java title="cs336/PairCounting.java"
static Map<Pair, Long> countPairs(List<Pretoken> corpus) {
    Map<Pair, Long> counts = new HashMap<>();
    for (Pretoken word : corpus) {
        List<Integer> ids = word.tokens();
        for (int i = 0; i + 1 < ids.size(); i++) {
            Pair pair = new Pair(ids.get(i), ids.get(i + 1));
            counts.merge(pair, word.count(), Math::addExact);
        }
    }
    return counts;
}
```

写统计代码时最容易忽视的是**平局（Tie-breaking）**。举个极小的例子：假设语料里 `low` 出现 3 次、`lower` 出现 2 次，那么相邻对 `(l, o)` 和 `(o, w)` 的总频次都是 `5`。

如果直接写 `counts.entrySet().stream().max(comparingByValue())`，在频率并列时就会隐式依赖 `HashMap` 的内部遍历顺序——同一份语料在不同 JVM 或不同哈希种子下，可能会训练出两份完全不同的词表。因此并列时必须制定明确的确定性规则：本节示例采用「频率最高优先，并列时按 `TokenId` 字典序比较」；如果要对齐特定课程测试（例如 CS336 Assignment 1），则应当严格遵循该测试要求的字节序 tie-break 规则。

## 41.4 执行一次合并

选出这一轮要合并的最高频 `pair` 并分配好新编号 `newId` 后，接下来要在每个 `Pretoken` 里把相邻的 `(left, right)` 替换成 `newId`：

```java title="cs336/MergePair.java"
static List<Integer> mergePair(List<Integer> ids, Pair pair, int newId) {
    List<Integer> out = new ArrayList<>();
    for (int i = 0; i < ids.size();) {
        if (i + 1 < ids.size()
                && ids.get(i) == pair.left()
                && ids.get(i + 1) == pair.right()) {
            out.add(newId);
            i += 2;
        } else {
            out.add(ids.get(i));
            i++;
        }
    }
    return List.copyOf(out);
}
```

注意这里一个非常微妙的边界细节：如果序列是 `[a, a, a]`，而要合并的对是 `(a, a)`，统计阶段 `countPairs` 会在索引 `0..1` 和 `1..2` 分别数出一次，得出频次 `2`；但实际执行替换时，必须**从左向右、非重叠**地前进（匹配成功就 `i += 2`），于是 `[a, a, a]` 只会合并出 `[aa, a]`，发生 1 次替换。千万不要误把统计出的原始 Pair 频次直接等价成合并后的替换次数。

## 41.5 完整训练循环

把「统计 Pair → 选最高频并按确定性规则打破平局 → 创建新 Token → 替换语料」串起来，就得到了完整的 BPE 训练主循环：

```java title="cs336/BpeTrainer.java"
static List<Merge> train(List<Pretoken> corpus, int mergeCount, int firstNewId) {
    List<Merge> merges = new ArrayList<>();
    Comparator<Map.Entry<Pair, Long>> order =
            Comparator.<Map.Entry<Pair, Long>>comparingLong(Map.Entry::getValue)
                    .thenComparingInt(e -> e.getKey().left())
                    .thenComparingInt(e -> e.getKey().right());

    for (int i = 0; i < mergeCount; i++) {
        var best = countPairs(corpus).entrySet().stream().max(order);
        if (best.isEmpty()) {
            break;
        }
        Pair pair = best.get().getKey();
        int newId = Math.addExact(firstNewId, i);
        merges.add(new Merge(pair, newId));
        corpus = corpus.stream()
                .map(p -> new Pretoken(mergePair(p.tokens(), pair, newId), p.count()))
                .toList();
    }
    return List.copyOf(merges);
}
```

需要坦诚说明的是，上面这套朴素实现每一轮都要重新全量扫描整个 `corpus`，写起来逻辑清晰、极易验证正确性，但真拿去跑几 GB 语料时会慢得难以接受。

工业级的高效实现会用增量更新代替全量重扫：维护一张 `Pair -> 受影响的 Pretoken` 倒排索引、一张实时频率表以及一个可验证的优先队列。每次合并某条序列时，只扣除被破坏的旧 Pair 贡献、加上新形成的 Pair 贡献；优先队列里过时的旧记录不必立刻删掉，可以采用延迟删除，等它被弹出堆顶时再核对当前真实频次与版本号是否一致。

```mermaid title="BPE 训练的循环"
flowchart LR
  A["UTF-8 + pretokenize"] --> B["统计 Pair"]
  B --> C["选最高频 Pair"] --> D["创建新 Token"]
  D --> E["更新受影响序列与频率"] --> B
```

## 41.6 编码不是重新训练

训练的产物不是一张孤立的词表，而是一份**带有严格先后顺序的合并规则列表 `merges`**。

对新文本做编码（`encode`）时，同样先按完全相同的正则切出 pre-token，然后严格依照训练学到的 `merges` 优先级顺序逐条执行合并：

```java title="cs336/BpeEncoder.java"
static List<Integer> encodePretoken(List<Integer> input, List<Merge> merges) {
    List<Integer> ids = List.copyOf(input);
    for (Merge m : merges) {
        ids = mergePair(ids, m.pair(), m.tokenId());
    }
    return ids;
}
```

这里绝不能犯两个概念性错误：既不能重新去统计当前待编码句子里哪个 Pair 出现最多，也不能直接拿词表做贪心的「最长字节串匹配」来代替 BPE——两者切出的 Token 边界都可能与训练顺序不一致，从而喂给模型完全没见过的切分模式。

和训练一样，上面按顺序遍历全部 `merges` 的编码写法胜在清晰。如果词表有十万级合并规则，工程上会把 `merges` 建成一张 `Pair -> rank` 优先级查找表，对当前 pre-token 序列用一个局部小顶堆只弹出序列里实际存在的最高优先级 Pair 来合并，避免每遇到一个短词就空跑几万轮规则扫描。

## 41.7 构造词表并解码

既然每个新 Token 都是由左右两个旧 Token 拼起来的，整张解码词表就可以从初始的 256 个单字节出发，沿着 `merges` 顺序一路拼接出来：

```java
Map<Integer, byte[]> vocab = new HashMap<>();
for (int i = 0; i < 256; i++) {
    vocab.put(i, new byte[] { (byte) i });
}
for (Merge m : merges) {
    vocab.put(
            m.tokenId(),
            concatBytes(vocab.get(m.pair().left()), vocab.get(m.pair().right())));
}
```

解码时，查出每个 `id` 对应的字节片段，全部写入同一个缓冲流后再一次性转成 UTF-8 字符串：

```java title="cs336/BpeDecoder.java"
String decode(List<Integer> ids, Map<Integer, byte[]> vocab) {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    for (int id : ids) {
        byte[] bytes = Objects.requireNonNull(vocab.get(id));
        out.writeBytes(bytes);
    }
    return out.toString(StandardCharsets.UTF_8);
}
```

在解码和边界处理上，有三个工程细节必须提前说清楚：

- **可逆性前提**：对于合法的 UTF-8 文本，只要输入本身是合法 Unicode 且没有做破坏性的标准化（Normalization），`encode -> decode` 应当能够无损还原原始文本。
- **不完整字节流的流式解码**：模型在推理时任意生成的 Token 组合，在某一步截断处未必恰好凑成合法的 UTF-8 字符（尤其是多字节汉字或 Emoji 刚吐出一半的时候）。如果服务端做流式输出，不能每步都硬解码吐出 `U+FFFD` 替换符，而需要维护增量的未完成字节缓冲区，等凑齐完整字符再刷给前端。
- **特殊 Token 隔离**：`BOS`、`EOS`、`PAD` 等特殊 Token 应当使用独立保留的 ID，并在切分阶段直接匹配抽离，绝不允许被普通 BPE 规则跨越或合并。

## 41.8 Tokenizer 怎么评估？

衡量一套 Tokenizer 好不好，不能只盯着词表大小，还要看它把真实语料压缩到了什么程度：

```java
record TokenizerMetrics(long utf8Bytes, long tokens, long vocabSize) {

    double bytesPerToken() {
        return (double) utf8Bytes / tokens;
    }
}
```

实际评测时，通常要综合考察编码速度、`bytes/token` 压缩率、不同语言和代码领域之间的 Token 膨胀差异、特殊 Token 处理是否正确、往返编解码可逆性，以及词表变大后对 Embedding 和 LM Head 参数量的额外开销。

最后提醒一个做对比实验时极其常见的错误：**使用不同 Tokenizer 的模型，不能直接横向比较 NLL 或 Perplexity**——把词切得越碎，单个 Token 越好猜，Token 级平均 NLL 看起来就越低，但这只是粒度把戏，不代表模型更聪明。

如果一定要跨 Tokenizer 比较同一批模型在**同一份原始文本**上的压缩能力，可以把整段文本的总自然对数损失折算成 **bits per byte**：用总 NLL 除以 `ln(2)` 和原始文本的 UTF-8 字节数。即便如此，依然要确保所有模型在边界计分约定（例如是否计入 `BOS`/`EOS`）和原始评估语料上完全统一。

本章提供朴素 BPE 训练与编码的具体 Java 算法；若要组装成完整可运行的 Tokenizer，还需要补齐 `imports`、`concatBytes` 工具方法、与训练对齐的正则 pre-tokenizer 以及特殊 Token 策略。参考 [CS336 Assignment 1](https://cs336.stanford.edu/)。

下一章：有了 Tokenizer，我们能把任何文本变成数字。但如果喂进去的是原始互联网抓取的网页，模型学到的只会是导航菜单、广告模板和满屏重复。我们得先学会怎么把原始网页清洗成真正可训练的语料。

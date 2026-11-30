---
title: 每层只该产生一个增量：用强类型 Java 重讲 CS336（十六）
description: 把 Layer 的职责从「替换状态」改成「产出一个增量」，恒等映射变成「输出零增量」，十层 0.1 的衰减变成 1.1。然后看 Pre-Norm 与 Post-Norm 差在哪一条路径上。
date: 2026-12-15
category: CS336
tags:
  - Java
  - CS336
  - 残差连接
  - Pre-Norm
---

上一课我们解决了数值尺度的问题。

现在解决深层网络的另一个问题：怎么让每一层在提取新信息的同时，不必重新构造已经获得的信息？

## 第十六课：Residual Connection 残差连接

### 16.1 重新审视 Layer

之前定义的 Layer：

```java title="cs336/Layer.java"
public interface Layer {

    Vector forward(Vector input);
}
```

堆叠多个 Layer：

```java
Vector x = embedding.encode(token);

x = layer1.forward(x);
x = layer2.forward(x);
x = layer3.forward(x);
```

每一层都用自己的计算结果替换上一层的输出。

假设某一层暂时没学到有用的东西，甚至把输入全映射成零：

```java
x = layer2.forward(x);

// Vector(0, 0, 0, ...)
```

此前的信息就一起没了。

每一步都是覆盖写，没有任何东西能阻止一次糟糕的变换清空历史。

那能不能重新定义 Layer 的职责：它不生成完整的新状态，只生成对原状态的修改量？

### 16.2 从状态替换到增量更新

先引入两个语义不同的类型：

```java title="cs336/StateTypes.java"
public record HiddenState(Vector value) {
}

public record StateDelta(Vector value) {
}
```

这两个类型的意义全在签名上：`StateDelta` 不是 `HiddenState`，所以「用增量直接替换状态」这件事在编译期就写不出来。

然后重新定义接口：

```java title="cs336/ResidualLayer.java"
public interface ResidualLayer {

    StateDelta compute(HiddenState input);
}
```

这个 Layer 不再返回新的 `HiddenState`，它只返回需要添加的信息。

```java title="cs336/StateTypes.java"
static HiddenState update(HiddenState state, StateDelta delta) {

    return new HiddenState(state.value().add(delta.value()));
}
```

调用方式：

```java
StateDelta delta = layer.compute(state);

state = update(state, delta);
```

这就是 Residual Connection。

```sketch title="原始状态绕过计算层" note="那条绕过去的路径叫 Skip Connection；加法是这里唯一的汇合点。"
<svg viewBox="0 0 704 200">
  <rect class="panel" x="0" y="0" width="704" height="200" rx="10"/>
  <text class="caps" x="24" y="26">RESIDUAL</text>
  <g class="node plain"><rect x="24" y="76" width="150" height="44" rx="4"/><text class="mid" x="99" y="103">HiddenState</text></g>
  <path class="edge" d="M178 76 H240" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="244" y="76" width="160" height="44" rx="4"/><text class="mid" x="324" y="103">ResidualLayer</text></g>
  <path class="edge" d="M408 76 H470" marker-end="url(#arrow)"/>
  <g class="node violet"><rect x="474" y="76" width="70" height="44" rx="4"/><text class="mid" x="509" y="103">＋</text></g>
  <path class="edge" d="M548 98 H610" marker-end="url(#arrow)"/>
  <text class="small" x="616" y="103">HiddenState</text>
  <path class="edge dash" d="M99 124 V164 H509 V126" marker-end="url(#arrow)"/>
  <text class="small" x="120" y="182">Skip Connection</text>
  <text class="small" x="250" y="182">增量算完之前，原状态一直原封不动</text>
</svg>
```

计算规则简单到不像话：

```java
output = input.add(layer.forward(input));
```

但这个微不足道的加法，改变了深层网络的训练性质。

### 16.3 Identity Mapping 恒等映射

假设我们想让某一层什么都不做。

普通 Layer 需要学习一个恒等函数：

```java
Vector forward(Vector input) {
    return input;
}
```

如果内部是带多个矩阵和激活函数的 MLP，学出精确的恒等映射并不容易——它得让两组矩阵恰好互为逆运算。

Residual Layer 只需要让自己的输出为零：

```java
Vector forward(Vector input) {
    return Vector.zeros(input.dimension());
}
```

最终结果：

```java
output = input.add(zero);

// output == input（数值相同）
```

一个残差层可以通过学零增量，自然退化成恒等映射。

模型不必重新学习「如何保留原信息」，只需要学习「如何修改信息」。深度于是变成了一件可以逐步叠加的事：先保证不破坏，再谈改进。

不过，实际模型通常不会把所有权重初始化为零，那样会阻碍梯度传播，也会破坏参数之间的对称性。

### 16.4 为什么残差连接有利于反向传播？

回忆第八课的自动微分引擎。

假设一个极简模型，每层都把输入乘以 0.1：

```java
double layer(double input) {
    return input * 0.1;
}
```

它的局部导数是：

```java
double derivative(double input) {
    return 0.1;
}
```

连续经过十层，按链式法则：

```java
double gradient = Math.pow(0.1, 10);

// 1.0E-10
```

梯度几乎消失了。这叫 Gradient Vanishing（梯度消失）。

现在加入残差连接：

```java
double residualLayer(double input) {
    return input + layer(input);
}
```

展开：

```java
return input + input * 0.1;
```

求导：

```java
double derivative(double input) {
    return 1.0 + 0.1;
}
```

注意那个额外的 `1.0`——它来自原始输入直接通向输出的路径。

```stats title="十层之后的梯度" meta="每层局部导数 0.1" note="简化标量模型：假设每层局部导数相同，最终输出的初始梯度为 1。"
## 普通网络
链式相乘 | 1.0000e-10 | 0.1¹⁰
## 残差网络
链式相乘 | 2.5937 | 1.1¹⁰
```

在真实神经网络里，导数是矩阵而不是单个数字，但原理一致：残差连接给梯度提供了一条额外的直接通路。

当然，它不保证梯度永远稳定。上面这个式子同样会乘到爆炸——`1 + local` 大于 1 时，十层之后就是 2.59 而不是 1。

这也是为什么残差连接通常要和 Normalization、合适的参数初始化一起用。

### 16.5 Residual Stream 残差流

现在可以用一个新视角理解 Transformer。

整个 Transformer 维护着一个不断演化的隐藏状态：

```java
HiddenStates residualStream = embedding.forward(tokens);
```

Attention 从中读取信息，生成增量：

```java
residualStream = residualStream.add(
        attention.forward(residualStream));
```

MLP 同样读取状态，生成增量：

```java
residualStream = residualStream.add(
        mlp.forward(residualStream));
```

然后不断重复。

从这个角度看：

- Attention 负责在不同 Token 之间传递信息。
- MLP 负责对每个 Token 的信息做非线性加工。
- Residual Stream 负责承载各层累积的表示。

Residual Stream 不是额外的数据库，也不是持久化记忆，它就是贯穿整个网络的那个 `HiddenStates` Tensor。

每一层都是在这个共享状态上做一次读—改—写，而不是把一个值传给下一个函数。

### 16.6 Pre-Norm 与 Post-Norm

现在同时有了 RMSNorm 和 Residual Connection。那么 Normalization 该放哪儿？

存在两种主要架构。

Post-Norm：先更新，再归一化。

```java title="cs336/PostNormBlock.java"
HiddenStates forward(HiddenStates input) {

    StateDelta delta = attention.compute(input);

    HiddenStates updated = input.add(delta);

    return norm.forward(updated);
}
```

Pre-Norm：先归一化计算分支，再更新。

```java title="cs336/PreNormBlock.java"
HiddenStates forward(HiddenStates input) {

    HiddenStates normalized = norm.forward(input);

    StateDelta delta = attention.compute(normalized);

    return input.add(delta);
}
```

```sketch title="归一化站在哪一边" note="Pre-Norm 的残差路径上没有任何算子；Post-Norm 每层都要穿过一次归一化。"
<svg viewBox="0 0 704 270">
  <rect class="panel" x="0" y="0" width="704" height="270" rx="10"/>
  <text class="small" x="24" y="76">Pre-Norm</text>
  <path class="edge" d="M100 71 H136" marker-end="url(#arrow)"/>
  <text class="small" x="106" y="62">x</text>
  <g class="node plain"><rect x="140" y="52" width="110" height="38" rx="4"/><text class="mid" x="195" y="76">RMSNorm</text></g>
  <path class="edge" d="M252 71 H266" marker-end="url(#arrow)"/>
  <g class="node blue"><rect x="270" y="52" width="110" height="38" rx="4"/><text class="mid" x="325" y="76">Attention</text></g>
  <path class="edge" d="M382 71 H396" marker-end="url(#arrow)"/>
  <g class="node violet"><rect x="400" y="52" width="110" height="38" rx="4"/><text class="mid" x="455" y="76">＋</text></g>
  <path class="edge" d="M512 71 H526" marker-end="url(#arrow)"/>
  <text class="small" x="532" y="76">输出</text>
  <path class="edge dash" d="M120 90 V118 H455 V94" marker-end="url(#arrow)"/>
  <text class="small" x="24" y="186">Post-Norm</text>
  <path class="edge" d="M100 181 H136" marker-end="url(#arrow)"/>
  <text class="small" x="106" y="172">x</text>
  <g class="node blue"><rect x="140" y="162" width="110" height="38" rx="4"/><text class="mid" x="195" y="186">Attention</text></g>
  <path class="edge" d="M252 181 H266" marker-end="url(#arrow)"/>
  <g class="node violet"><rect x="270" y="162" width="110" height="38" rx="4"/><text class="mid" x="325" y="186">＋</text></g>
  <path class="edge" d="M382 181 H396" marker-end="url(#arrow)"/>
  <g class="node plain"><rect x="400" y="162" width="110" height="38" rx="4"/><text class="mid" x="455" y="186">RMSNorm</text></g>
  <path class="edge" d="M512 181 H526" marker-end="url(#arrow)"/>
  <text class="small" x="532" y="186">输出</text>
  <path class="edge dash" d="M120 200 V228 H325 V204" marker-end="url(#arrow)"/>
  <text class="small" x="24" y="258">Pre-Norm：归一化在分支上。Post-Norm：每一层的输出都要先被归一化一次。</text>
</svg>
```

现代 LLM 广泛使用 Pre-Norm。

它的重要优势是：残差流里的直接传播路径不会被每一层的归一化打断，深层训练更稳。

但这不意味着 Pre-Norm 的最终模型性能一定更好——它主要买的是「训得动」，不是「训得好」。Post-Norm 在充分调参和合适初始化下也能训练，只是容错更低。

### 16.7 组装第一个 TransformerBlock

现在终于可以组合此前学过的绝大部分组件：

```java title="cs336/TransformerBlock.java"
public final class TransformerBlock {

    private final RMSNorm attentionNorm;
    private final RMSNorm mlpNorm;

    private final MultiHeadAttention attention;
    private final MLP mlp;

    public HiddenStates forward(HiddenStates input) {

        HiddenStates x = input;

        // Attention 子层
        x = x.add(
                attention.forward(
                        attentionNorm.forward(x)));

        // MLP 子层
        x = x.add(
                mlp.forward(
                        mlpNorm.forward(x)));

        return x;
    }
}
```

其中 Attention 已经包含此前学过的 QKV、RoPE 和 Causal Mask。

严格的 Shape 契约：

```java
// Input
Tensor(8, 1024, 512);

// Attention Output
Tensor(8, 1024, 512);

// MLP Output
Tensor(8, 1024, 512);

// Block Output
Tensor(8, 1024, 512);
```

所有残差增量必须与原状态拥有相同的 Shape。

于是可以任意堆叠：

```java
for (TransformerBlock block : blocks) {
    hidden = block.forward(hidden);
}
```

这就是现代 Decoder-only Transformer 的主体架构。

这里采用 Pre-Norm 设计，代码仍是教学级接口实现，省略了构造器和完整的张量自动微分支持。

### 16.8 下一步

我们的 MLP 仍是第五课那个传统设计：

```java
return down.forward(
        activation.forward(
                up.forward(input)));
```

但现代语言模型通常用另一种更有表达能力的设计：

```java
Vector gate = silu.forward(Wgate.forward(input));

Vector value = Wup.forward(input);

return Wdown.forward(
        gate.multiplyElementWise(value));
```

下一课：SwiGLU 与 Gated Feed-Forward Network（门控前馈网络）。

我们会推导为什么要引入第三个权重矩阵、门控如何实现输入相关的特征调节，以及为什么现代 Transformer 的 FFN 通常占掉整个模型的大部分参数。
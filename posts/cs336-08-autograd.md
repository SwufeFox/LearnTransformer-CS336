---
title: 前向算数值，反向传导数：用强类型 Java 重讲 CS336（八）
description: 手写一个标量自动微分：每个运算只记下自己的局部导数，backward() 逆拓扑遍历一遍、用 += 把梯度累加回去。为什么必须是 += 而不是 =，以及 O(M) 到底省掉了什么。
date: 2026-12-07
category: CS336
tags:
  - Java
  - CS336
  - 自动微分
  - 计算图
---

上一课我们发现数值微分要为每个参数重新执行一次前向传播。

但神经网络里的运算并不是彼此独立的，它们之间存在依赖关系。

利用这种依赖关系，就可以避免重复计算。

## 第八课：Chain Rule 与 Computational Graph

### 8.1 复合函数

假设有两个函数：

```java
double f(double x) {
    return x * 2;
}

double g(double x) {
    return x * x;
}
```

组合起来：

```java
double h(double x) {
    double a = f(x);
    double b = g(a);

    return b;
}
```

输入 `3.0`，执行过程如下：

```java
double x = 3.0;
double a = f(x); // 6.0
double b = g(a); // 36.0
```

现在的问题是：x 的微小变化，会对最终结果 b 产生多大影响？

不必直接求整个 `h()` 的导数，而是分别计算两个函数的局部导数：

```java
double derivativeF(double x) {
    return 2.0;
}

double derivativeG(double x) {
    return 2.0 * x;
}
```

然后把局部导数乘起来：

```java
double da_dx = derivativeF(3.0); //  2.0
double db_da = derivativeG(6.0); // 12.0

double db_dx = db_da * da_dx;    // 24.0
```

```sketch title="链式法则：两段局部导数，乘起来" note="h(x) = (2x)² = 4x²，直接求导是 8x，在 x = 3 处同样是 24。"
<svg viewBox="0 0 704 170">
  <rect class="panel" x="0" y="0" width="704" height="170" rx="10"/>
  <text class="caps" x="24" y="30">CHAIN RULE</text>
  <g class="node plain"><rect x="24" y="52" width="96" height="40" rx="4"/><text class="mid" x="72" y="77">x = 3.0</text></g>
  <path class="edge" d="M124 72 H210" marker-end="url(#arrow)"/>
  <text class="small" x="130" y="64">f′ = 2</text>
  <g class="node plain"><rect x="214" y="52" width="120" height="40" rx="4"/><text class="mid" x="274" y="77">a = 6.0</text></g>
  <path class="edge" d="M338 72 H424" marker-end="url(#arrow)"/>
  <text class="small" x="344" y="64">g′ = 2a = 12</text>
  <g class="node blue"><rect x="428" y="52" width="130" height="40" rx="4"/><text class="mid" x="493" y="77">b = 36.0</text></g>
  <text class="small" x="24" y="128">每一段只算「我这个运算的导数」，谁也不用知道整条链长什么样。</text>
  <text class="small" x="24" y="148">2 × 12 = 24，与 8x 在 x = 3 处的值一致。</text>
</svg>
```

这就是 Chain Rule（链式法则）。

前向传播负责计算数值，反向传播负责传递导数。

### 8.2 从函数升级为计算图

回到上一课的训练模型：

```java
double weight = 2.0;
double input  = 3.0;
double target = 12.0;

double prediction = input * weight;
double error = prediction - target;
double loss = error * error;
```

这段程序实际上隐含了一张有向无环图（DAG）。

每一个中间变量都是一个节点，每一次运算都建立节点之间的依赖关系。

```mermaid title="五行代码就是一张 DAG" note="error 同时是两个乘法的左操作数，所以反向时它的梯度要收两次——这就是下一节那个 += 的理由。"
flowchart LR
  I["input = 3.0"] --> P["prediction = input × weight"]
  W["weight = 2.0"] --> P
  P --> E["error = prediction − target"]
  T["target = 12.0"] --> E
  E --> L["loss = error × error"]
```

如果能在执行代码时自动记录这些关系，那么求导也可以自动化。

这就是 Automatic Differentiation（自动微分）的基础。

### 8.3 定义可微分数据类型

普通的 `double` 只保存数值：

```java
double weight = 2.0;
```

我们需要一种新类型，同时保存数值、梯度和计算依赖：

```java title="cs336/Scalar.java"
public final class Scalar {

    final double value;

    double grad = 0.0;

    final List<Edge> parents;
}
```

其中：

```java title="cs336/Edge.java"
public record Edge(Scalar parent, double localDerivative) {
}
```

`Edge` 表示当前节点依赖哪个父节点，以及当前节点对该父节点的局部导数。

例如：

```java
Scalar a = Scalar.of(3.0);
Scalar b = Scalar.of(2.0);

Scalar c = a.multiply(b);
```

对于乘法：

```java
double c = a * b;
```

固定 `b` 时，`c` 对 `a` 的导数就是 `b`；固定 `a` 时，`c` 对 `b` 的导数就是 `a`。

因此 `multiply()` 可以这样实现：

```java title="cs336/Scalar.java"
Scalar multiply(Scalar other) {

    return new Scalar(
            this.value * other.value,

            List.of(
                    new Edge(this, other.value),
                    new Edge(other, this.value)));
}
```

注意这里做了两件事：

- 计算乘法的结果。
- 记录此次乘法的局部导数。

求导所需要的信息，已经在前向传播时准备好了。

顺带一个类型上的细节：`Scalar` 没有重写 `equals`/`hashCode`，也就是身份语义——图上两个数值相同的节点是两个不同的节点。后面用 `Set<Scalar>` 做「访问过没有」的判断，靠的正是这一点；要是按数值相等去重，`x.multiply(x)` 里的 `x` 会被当成一个节点，梯度就少收一半。

### 8.4 其他基础运算

同样的思路可以推广到其他运算：

```java title="cs336/Scalar.java"
Scalar add(Scalar other) {
    return new Scalar(
            this.value + other.value,
            List.of(
                    new Edge(this, 1.0),
                    new Edge(other, 1.0)));
}

Scalar subtract(Scalar other) {
    return new Scalar(
            this.value - other.value,
            List.of(
                    new Edge(this, 1.0),
                    new Edge(other, -1.0)));
}
```

甚至可以写激活函数：

```java title="cs336/Scalar.java"
Scalar relu() {
    return new Scalar(
            Math.max(0.0, this.value),
            List.of(
                    new Edge(this, this.value > 0.0 ? 1.0 : 0.0)));
}
```

这里约定 ReLU 在零点取梯度 0，尽管它在数学意义上于该点不可微——上一课说过，这正是 ReLU 比 SiLU 粗糙的地方。

每个运算只需要知道自己的局部求导规则，不需要知道整个神经网络是什么结构。

这是非常重要的工程抽象。它就是 Autograd 能对任意架构通用的原因：没有人为 Transformer 写过求导代码。

### 8.5 反向传播如何执行？

假设前向传播已经完成，拿到了最终的 Loss 节点。

首先设置：

```java
loss.grad = 1.0;
```

因为 Loss 对自身的导数必然是 1。

然后遍历它的父节点：

```java title="cs336/Scalar.java"
void propagateGradient() {

    for (Edge edge : parents) {

        edge.parent().grad += this.grad * edge.localDerivative();
    }
}
```

这一行就是反向传播的核心：

```java
parent.grad += current.grad * localDerivative;
```

乘法负责实现链式法则，加法负责合并来自不同计算路径的梯度。

为什么必须用 `+=` 而不是 `=`？

考虑这样一段代码：

```java
Scalar x = Scalar.of(3.0);

Scalar y = x.multiply(x);
```

虽然只有一个变量 `x`，但它在乘法里出现了两次。反向传播时：

```java
x.grad += 3.0;
x.grad += 3.0;

// x.grad == 6.0
```

而 `y = x²` 的导数本来就是 `2x = 6`。用 `=` 的话，第二次写入会覆盖第一次，得到 3——错得还很安静。

因此，计算图中所有通向同一个节点的梯度贡献，都必须累加。

### 8.6 拓扑排序

还有一个问题：如果某个节点的输出被多个后续节点使用，必须先收集完它的所有梯度，再继续往前传。

所以反向传播不能随意遍历节点。先做一次拓扑排序：

```java title="cs336/Scalar.java"
void topologicalSort(Scalar node, Set<Scalar> visited, List<Scalar> order) {

    if (!visited.add(node)) {
        return;
    }

    for (Edge edge : node.parents) {
        topologicalSort(edge.parent(), visited, order);
    }

    order.add(node);
}
```

从 `loss` 出发，得到的顺序是：

```java
[input, weight, prediction, target, error, loss]
```

（两个叶子谁在前取决于 `Edge` 插入的顺序，不影响结果；要紧的是每个节点都排在它的所有子节点之后。）

然后反转：

```java
Collections.reverse(order);
```

这样就能保证，每个节点在传播梯度之前，它的下游节点已经算完了。

完整的反向传播：

```java title="cs336/Scalar.java"
void backward() {

    List<Scalar> order = new ArrayList<>();
    Set<Scalar> visited = new HashSet<>();

    topologicalSort(this, visited, order);

    Collections.reverse(order);

    // 清除上一次反向传播残留的梯度
    for (Scalar node : order) {
        node.grad = 0.0;
    }

    this.grad = 1.0;

    for (Scalar node : order) {
        node.propagateGradient();
    }
}
```

`backward()` 里的清零和 `optimizer.zero_grad()` 是同一件事，只是位置不同：我们每次重建整张图，所以清在 `backward()` 开头；PyTorch 复用参数对象，所以要在外面手动清。

### 8.7 第一次自动微分训练

现在可以把原来的模型改写成可自动求导的版本：

```java title="cs336/Train.java"
Scalar weight = Scalar.of(2.0);
Scalar input  = Scalar.of(3.0);
Scalar target = Scalar.of(12.0);

// Forward
Scalar prediction = input.multiply(weight);

Scalar error = prediction.subtract(target);

Scalar loss = error.multiply(error);

// Backward
loss.backward();
```

此时：

```data title="一次 backward() 之后" bars="grad" note="没有对 weight 做任何试探；这些数全部来自局部导数相乘。"
节点 | value | grad
loss | 36.0000 | 1.0000
error | -6.0000 | -12.0000
prediction | 6.0000 | -12.0000
weight | 2.0000 | -36.0000
```

我们没有对 `weight` 做任何数值试探，而是直接利用计算图和局部导数，算出了它对 Loss 的影响。

最后更新参数：

```java
double learningRate = 0.05;

weight = Scalar.of(weight.value - learningRate * weight.grad);

// weight.value == 3.8
```

下一轮重新构建计算图即可。

这里实现的是教学用的标量自动微分，省略了构造器等样板代码，尚未编译测试。真实框架对张量批量求导，而不是给每个浮点数造一个 Java 对象——一个 512 维向量走一遍这一课的实现，会创建成千上万个 `Scalar`，每个都带一个 `List<Edge>`。这就是下一课要换 `Tensor` 的直接原因。

### 8.8 理解 PyTorch 的三个核心操作

现在再看 PyTorch 训练代码：

| PyTorch | 我们的 Java 实现 |
| --- | --- |
| `model(input)` | 构建计算图并计算数值 |
| `loss.backward()` | 逆拓扑遍历并传播梯度 |
| `optimizer.step()` | 根据梯度更新参数 |
| `optimizer.zero_grad()` | 清空参数梯度 |

它已经不再是黑盒。

如果一个计算图包含 M 个基础标量运算，那么这种反向自动微分的复杂度通常是 O(M)，而不是对每个参数重新执行整个计算图。

代价则是要保存计算依赖和必要的中间结果。这也是为什么训练不仅需要存参数，还需要额外的显存来存 Activation（中间激活值）——上一课算过的那 1.6 GB，还没算这一块。

下一课：Tensor 与 Shape System（张量与形状系统）。

我们会把 `Scalar` 扩展成能做向量、矩阵、广播和批量运算的 `Tensor`，理解为什么 GPU 能高效训练拥有数十亿参数的模型。
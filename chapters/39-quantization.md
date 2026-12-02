---
title: '四位权重不是四位浮点运算'
subtitle: 'Quantization、PTQ、QAT 与低精度推理'
description: '从 scale 与 zero point 推导整数编码，分析分组量化、位打包存储账、权重解包与实际推理收益。'
---

前面的混合精度训练主要讨论浮点格式之间的取舍。这一章我们要再往下压一步，讨论整数与低位宽量化（Quantization）：不再为每个权重保留一个完整的浮点数，而是只保存紧凑的离散整数编码，外加少量用于还原尺度的解释参数。

核心动机在上一章已经算过了——Decode 阶段常常卡在读取权重的显存带宽上。如果每个权重占用的字节数减半甚至变成四分之一，从 HBM 搬运权重的时间下界就能成比例下降。

## 39.1 量化需要 scale

量化的本质，是把一段连续的实数范围映射到有限个离散整数代码 `[minCode, maxCode]` 上。要完成这个映射，至少需要两个参数：缩放步长 `scale` 和零点偏移 `zeroPoint`。

先把编码和解码的契约写进一个强类型 record：

```java title="cs336/Quantizer.java"
public record Quantizer(double scale, int zeroPoint, int minCode, int maxCode) {

    public Quantizer {
        if (!Double.isFinite(scale) || scale <= 0 || minCode >= maxCode
                || zeroPoint < minCode || zeroPoint > maxCode) {
            throw new IllegalArgumentException();
        }
    }

    int encode(double x) {
        if (!Double.isFinite(x)) {
            throw new IllegalArgumentException();
        }
        double code = Math.rint(x / scale) + zeroPoint;
        return (int) Math.max(minCode, Math.min(maxCode, code));
    }

    double decode(int q) {
        if (q < minCode || q > maxCode) {
            throw new IllegalArgumentException();
        }
        return scale * (q - zeroPoint);
    }
}
```

拿最常见的**对称 INT8** 来走一遍数值：码值范围取 `-127` 到 `127`，`zeroPoint = 0`。假设这组权重的最大绝对值是 `1.27`，那么 `scale = 1.27 / 127 = 0.01`。

原值 `0.236` 除以 `0.01` 后四舍五入，编码为 `24`；解码时乘回 `0.01`，重建得到 `0.24`。可以看到两类完全不同的误差：

- **舍入误差**：在未饱和区间内，理想最近舍入带来的误差最多只有半个 `scale`（这里是 `0.005`）。
- **截断（饱和）误差**：一旦输入超出 `[minCode, maxCode]` 能覆盖的范围，例如 `1.5`，就会被死死钳位在 `127`，重建值只能停在 `1.27`。

```data title="对称量化的舍入与饱和"
原值 | code | 重建值
0.236 | 24 | 0.24
-0.483 | -48 | -0.48
1.5 | 127 | 1.27
```

如果待量化的分布并不以零为中心（例如 ReLU 之后的非负激活值），对称量化会白白浪费掉一半的负整数编码空间。此时就需要**非对称量化**，通过非零的 `zeroPoint` 把真实数值区间整体平移对齐到整数区间。

写工程代码时还要留心一个边界情况：如果一整块张量全都是 `0`，算出来的最大绝对值也是 `0`。绝不能直接把 `0.0` 当作 `scale` 传入 `Quantizer`——构造函数已经拒绝了 `scale <= 0`，必须事先规定一个有效的正数替代值。

## 39.2 为什么一个异常值影响整个 Tensor？

只用一套全局 `scale` 量化整个大张量，很容易被极少数极端值毁掉精度。

设想一个 128 个元素的张量：其中 127 个权重安安静静地落在 `[-1, 1]` 之间，偏偏混进了 1 个值为 `100` 的异常值（Outlier）。如果按整张量的 `maxAbs / 127` 来确定 INT8 的 `scale`，`scale` 会被一口气拉高到接近 `0.79`。结果就是，那 127 个原本精细分布的小权重，在量化后几乎全部挤在 `-1`、`0`、`1` 这少数几个离散码值里，精度瞬间崩塌。

最直接的应对办法是**分组量化（Group-wise Quantization）**：不再让整个矩阵共扛同一个 `scale`，而是把连续的权重切成固定大小的小组，每一组各自算自己的 `scale`：

```java title="cs336/QuantizedGroup.java"
record QuantizedGroup(byte[] packedCodes, float scale, int elementCount) {
}

record GroupQuantizedWeight(List<QuantizedGroup> groups, Shape shape, int groupSize) {
}
```

`groupSize` 越小，每组越能贴合局部的数值尺度，异常值的影响也就被隔离在它所在的那个小组里。

但天下没有免费的午餐：分组越细，额外保存 `scale` 的元数据开销就越大，底层计算 kernel 的内存布局和解包逻辑也会更复杂。工程上最容易出错的地方在于约定不一致——`groupSize`、沿着哪个张量轴分组以及组的排列顺序，编码端和解码端必须严丝合缝地对齐。

## 39.3 INT4 的真实存储账

Java 乃至绝大多数硬件内存都没有直接按 4 bit 寻址的原生类型。要把权重压到 INT4，就需要手动把两个 4 bit 的编码打包进一个 8 bit 的 `byte` 里：

```java
byte pack(int low, int high) {
    if ((low & ~15) != 0 || (high & ~15) != 0) {
        throw new IllegalArgumentException();
    }
    return (byte) (low | (high << 4));
}

int low(byte b) {
    return Byte.toUnsignedInt(b) & 15;
}

int high(byte b) {
    return Byte.toUnsignedInt(b) >>> 4;
}
```

写这种位运算时有两个极易踩中的坑：

- Java 的 `byte` 是有符号类型，右移时如果直接写 `b >>> 4` 而不先转成 `Byte.toUnsignedInt(b)`，高位会被符号扩展出成串的 `1`。
- 上面这段代码处理的只是**无符号**的 4 bit 位模式（`0..15`）；如果要表达有符号 INT4，解码端必须严格按照约定解释符号位或减去对应的 `zeroPoint`。

来算一笔 1B 参数模型的真实存储账。如果不算任何元数据，INT4 原始编码本身大约占 `0.5 GB`。

假设采用分组量化，每 `64` 个元素额外保存一份 `2` 字节的 FP16/BF16 `scale`，那么元数据会再占去约 `31.25 MB`。两者相加约为 `0.53125 GB`（这里还没有计入可选的 `zeroPoint`、对齐 padding、保留不量化的敏感层以及内存分配器开销）。相比之下，未经量化的 BF16 权重需要约 `2 GB`——压缩比例非常可观。

## 39.4 Weight-only 不等于全 INT4 运算

看到「4 位量化」，很多人会下意识以为 GPU 是在用 4 位整数直接做乘法。在 LLM 推理里，更常见的是 **Weight-only 量化**，接口往往长这样：

```java
interface QuantizedLinear {
    Tensor forward(Tensor activation, GroupQuantizedWeight weight);
}
```

注意两个参数的类型：权重是紧凑存储的 `GroupQuantizedWeight`，而输入 `activation` 依然是 FP16 或 BF16。

算子真正执行时，kernel 从显存读入打包好的低位权重，在片上寄存器或共享内存里按 `scale` 解包还原，然后再和 FP16/BF16 激活做矩阵运算。

这里藏着一个经典的性能陷阱：如果图省事，先把整块低位权重解包还原成一张完整的 BF16 大矩阵**写回 HBM**，再去调用普通的 `matmul`，那么前面省下来的显存带宽收益几乎会被写回与重读抵消掉，峰值显存还得再吃一份完整 BF16 矩阵的账。

工程上常见的 `W8A8`、`W4A16` 等记号，分别指代权重（W）和激活（A）的存储或计算位数。即便使用了更低位宽，也必须确认累加器精度（例如 INT32 或 FP32 累加）是否足够。此外，量化本身并不会让不支持对应低位指令的普通硬件凭空变快——如果目标硬件没有对应的融合解包或低位张量核心支持，解包开销反而可能拖慢算力受限阶段的执行。

## 39.5 PTQ：训练后量化

模型训练完之后直接拿现成的 Checkpoint 做量化，叫作 **PTQ（Post-Training Quantization，训练后量化）**。通常需要一小批代表性的校准序列：

```java
record CalibrationSet(List<TokenSequence> sequences, String dataHash) {
}

interface PostTrainingQuantizer {
    QuantizedModel quantize(Model trained, CalibrationSet calibration);
}
```

最朴素的 PTQ 只盯着权重本身的数值范围定 `scale`；而更精细的方法会把 `CalibrationSet` 送进模型跑前向，借助真实的激活统计量来决定分组策略、裁剪阈值（clipping），甚至微调权重来补偿输出误差：

- **GPTQ** 利用二阶海森信息近似，逐列量化权重的同时，把产生的量化误差按比例补偿给尚未量化的剩余权重；
- **AWQ** 则根据激活通道的重要程度，对关键权重通道做等比例缩放保护，减少低位截断对核心输出通道的破坏。

使用校准集时有一条铁律：校准数据绝不能混入评测集或测试题的答案，否则量化后的评测分数就会失真。

## 39.6 QAT：训练时模拟量化误差

如果 PTQ 在极低位宽下掉点太厉害，另一种思路是在训练或微调阶段就让模型提前「感受」到量化的存在——这就是 **QAT（Quantization-Aware Training，量化感知训练）**。

前向传播时，权重会先经历一次「量化再反量化」的模拟截断（Fake Quantization），再参与矩阵乘法：

```java
Tensor forward(Tensor weight, Tensor input) {
    Tensor fakeQuantized = dequantize(quantize(weight));
    return input.matmul(fakeQuantized.transpose(-2, -1));
}
```

这里立刻会撞上一个微积分难题：量化核心里的取整函数 `round` 是阶梯状的，它的真实数学导数几乎处处为零——反向传播走到这里就会直接断掉。

QAT 常用的解法是 **STE（Straight-Through Estimator，直通估计器）**：前向老老实实做取整和截断，反向传播时则在非饱和区间内直接把上游梯度「原样放行」透传给原始权重。务必记住，STE 是一种人为构造的代理梯度（Surrogate Gradient），并不是 `round` 的真实数学导数。

## 39.7 量化如何验收？

验证一个量化版本是否真的能上线，不能只看某一个孤立的误差数字：

| 指标 | 意义 |
| --- | --- |
| 权重重建 MSE | 局部编码误差 |
| 层输出误差 | 激活分布下的真实传播 |
| Validation NLL / task accuracy | 端到端质量 |
| TTFT / TPOT | 实际推理效率 |
| 权重与 KV 峰值 | 部署资源需求 |

只报告「权重重建 MSE 很小」远远不够。不同网络层对数值扰动的敏感度差异很大，而且许多退化不会均匀地反映在平均困惑度上——长上下文记忆、多步数值推理以及低频罕见 Token 的表现，往往是最先崩坏的地方。

验收时应当始终把量化模型与**同一个原始未量化 Checkpoint** 配对评测，同时明确写清楚哪些层被量化了、哪些层保留了高精度（例如 Embedding 和 LM Head）。

参考 [GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)。

下一章：低位量化压低了单步读取权重的成本，但自回归生成的步数本身没有变少。我们能不能让大模型一次批量验算多个 Token？

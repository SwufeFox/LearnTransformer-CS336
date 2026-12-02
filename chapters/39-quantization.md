---
title: '四位权重不是四位浮点运算'
subtitle: 'Quantization、PTQ、QAT 与低精度推理'
description: '从 scale 与 zero point 推导整数编码，分析分组量化、校准误差、权重解包和实际吞吐。'
---

混合精度训练主要讨论浮点格式。本章讨论整数或低位编码量化：不再用一个完整浮点数直接保存每个权重，而是保存离散代码及其解释参数。

## 39.1 量化需要 scale

```java title="cs336/Quantizer.java"
public record Quantizer(double scale,int zeroPoint,int minCode,int maxCode) {
    public Quantizer {
        if (!Double.isFinite(scale) || scale<=0 || minCode>=maxCode ||
            zeroPoint<minCode || zeroPoint>maxCode) throw new IllegalArgumentException();
    }
    int encode(double x) {
        if (!Double.isFinite(x)) throw new IllegalArgumentException();
        double code = Math.rint(x/scale)+zeroPoint;
        return (int)Math.max(minCode,Math.min(maxCode,code));
    }
    double decode(int q) {
        if (q<minCode || q>maxCode) throw new IllegalArgumentException();
        return scale*(q-zeroPoint);
    }
}
```

对称 INT8 常用 -127…127、zeroPoint=0。若最大绝对值为 1.27，则 scale=0.01。原值 0.236 编码为 24，再解码为 0.24。非饱和区的理想最近舍入误差最多半个 scale；超出范围会被截断。

```data title="对称量化的舍入与饱和"
原值 | code | 重建值
0.236 | 24 | 0.24
-0.483 | -48 | -0.48
1.5 | 127 | 1.27
```

非对称量化使用 zeroPoint 将一个实数范围映射到整数区间，适用于不以零为中心的分布。scale 为零时（全零 tensor）应定义一个有效替代值。

## 39.2 为什么一个异常值影响整个 Tensor？

假设 127 个权重都在 [-1,1]，只有一个值 100。如果全张量用 maxAbs/127 作为 INT8 scale，绝大部分小权重只剩少数几个可表达值。

一种解决方法是分组量化。

```java title="cs336/QuantizedGroup.java"
record QuantizedGroup(byte[] packedCodes,float scale,int elementCount) {}
record GroupQuantizedWeight(List<QuantizedGroup> groups,Shape shape,int groupSize) {}
```

每一组独立保存 scale。组越小，通常更能适配局部尺度，但元数据越多，kernel 也可能更复杂。groupSize、量化轴及分组顺序必须和解码一致。

## 39.3 INT4 的真实存储账

4 bit 可以将两个 code 打包成一个 byte。

```java
byte pack(int low,int high) {
    if ((low&~15)!=0 || (high&~15)!=0) throw new IllegalArgumentException();
    return (byte)(low | (high<<4));
}
int low(byte b)  { return Byte.toUnsignedInt(b)&15; }
int high(byte b) { return Byte.toUnsignedInt(b)>>>4; }
```

这只是无符号 4 bit 位模式；若表示有符号 INT4，必须按照对应格式解释符号或 zero point。

一个 1B 参数模型，INT4 原始 code 约 0.5 GB。如果每 64 个元素保存一份 2 字节 scale，额外约 31.25 MB，不含 zero point、padding、未量化层及 allocator。总计约 0.53125 GB，而 BF16 权重约 2 GB。

## 39.4 Weight-only 不等于全 INT4 运算

```java
interface QuantizedLinear {
    Tensor forward(Tensor activation,GroupQuantizedWeight weight);
}
```

Weight-only 量化通常使用低位权重与 FP16/BF16 激活。kernel 加载并解包权重，按 scale 反量化，再进行支持的矩阵计算。若将完整权重先恢复到 BF16 大矩阵再写回 HBM，可能抵消低位存储的带宽收益。

W8A8、W4A16 等标记描述权重和 activation 的存储或计算策略，仍需确认累加精度。量化不自动让普通不支持低位指令的硬件更快。

## 39.5 PTQ：训练后量化

```java
record CalibrationSet(List<TokenSequence> sequences,String dataHash) {}
interface PostTrainingQuantizer {
    QuantizedModel quantize(Model trained,CalibrationSet calibration);
}
```

最简单 PTQ 只按权重范围量化；更复杂方法利用校准输入的激活统计，选择分组、scale、clipping，或调整权重以减少输出误差。GPTQ 利用二阶信息近似进行权重量化与误差补偿；AWQ 利用 activation 重要性等统计选择权重缩放策略。校准数据不应直接混入测试题答案。

## 39.6 QAT：训练时模拟量化误差

```java
Tensor forward(Tensor weight,Tensor input) {
    Tensor fakeQuantized = dequantize(quantize(weight));
    return input.matmul(fakeQuantized.transpose(-2,-1));
}
```

round 的普通导数几乎处处为零。Quantization-Aware Training 常使用 STE（straight-through estimator），在反向传播中给 fake quantization 一个近似梯度，例如非饱和区直接传递梯度。这是代理梯度，而非 round 的真正数学导数。

## 39.7 量化如何验收？

| 指标 | 意义 |
| --- | --- |
| 权重重建 MSE | 局部编码误差 |
| 层输出误差 | 激活分布下的真实传播 |
| Validation NLL / task accuracy | 端到端质量 |
| TTFT / TPOT | 实际推理效率 |
| 权重与 KV 峰值 | 部署资源需求 |

单独报告权重 MSE 不足以判断模型是否可用。不同层可能对误差敏感程度不同，长文本、数值推理和罕见 Token 的能力也可能退化。应与原始同一 checkpoint 配对评估，并明确量化范围。

参考 [GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)。下一章：低位模型只是降低单步成本，能不能让大模型一次验证多个 Token？

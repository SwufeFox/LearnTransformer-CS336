---
title: 'GPU 慢在等待数据，不只慢在计算'
subtitle: 'GPU、Tiling 与 Kernel Fusion'
description: '从主机提交到片上复用，解释线程块、矩阵算子、Triton 和正确的性能测量。'
---

上一章有了 Roofline 的理论上限。现在研究怎样让代码更接近这个上限。

## 26.1 Java 不会自动变成 GPU 程序

```java title="cs336/DeviceBackend.java"
public interface DeviceBackend {
    DeviceTensor matmul(DeviceTensor a, DeviceTensor b);
    DeviceTensor add(DeviceTensor a, DeviceTensor b);
    void synchronize();
}
```

主机 JVM 负责组织模型和提交任务；设备 kernel 负责实际计算。后端可以调用 CUDA、HIP 或其他设备运行时。普通 Java for 循环本身不会被自动翻译为高效 GPU kernel。

提交操作通常异步入队，函数返回不代表设备完成。前一算子的输出若仍在设备上，下一算子可以继续使用它，不必每一步都同步 CPU。

## 26.2 内存层级

```mermaid title="简化 GPU 内存层级"
flowchart TD
  A["CPU / 主机内存"] -->|PCIe 或设备互联| B["GPU 全局内存 HBM/GDDR"]
  B --> C["L2 Cache"]
  C --> D["SM: 共享内存 / L1"]
  D --> E["线程寄存器"]
  E --> F["计算单元 / 矩阵指令"]
```

越靠近计算单元，通常延迟越低、容量越小。全局内存容纳模型权重，片上内存用于短期数据复用。

CUDA 线程组织成 block，block 被 SM 调度；NVIDIA 的 warp 通常为 32 个线程。一个 block 内可以通过共享内存和同步协作，不同 block 不能假设任意相互同步。TPU 等加速器有不同的执行和存储结构，但同样需要协调数据搬运与矩阵计算。

## 26.3 从朴素 GEMM 到 Tiling

```java
for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
        float sum = 0;
        for (int k = 0; k < K; k++) {
            sum += a.get(i,k) * b.get(k,j);
        }
        c.set(i,j,sum);
    }
}
```

输出的多个位置会反复使用 A 的同一行和 B 的同一列。若每次都从全局内存读取，实际流量远大于理想最低流量。

把输出划分成 tile：

```java title="cs336/TileShape.java"
public record TileShape(int rows, int cols, int reduction) {}
TileShape tile = new TileShape(64,64,32);
```

一个 64×64 的输出 tile 由若干 64×32 和 32×64 的输入 tile 乘积累加而来。

```mermaid title="沿 K 轴累加 C tile"
flowchart LR
  A["A tile 64×32"] --> C["64×64 accumulator"]
  B["B tile 32×64"] --> C
  C --> D["下一 K tile"] --> C
  C --> E["写回最终 C"]
```

单次 tile 运算约 262144 FLOPs；输入 BF16 数据共 8192 字节。如果只计这些输入，该小步就有 32 FLOPs/byte 的复用强度。完整 GEMM 还要算输出写回及跨 tile 重复读取。

## 26.4 一个 CPU 参考实现

```java title="cs336/TiledReference.java"
static float[][] matmul(float[][] a, float[][] b, int tile) {
    int m = a.length, k = b.length, n = b[0].length;
    float[][] c = new float[m][n];
    for (int ii = 0; ii < m; ii += tile)
        for (int kk = 0; kk < k; kk += tile)
            for (int jj = 0; jj < n; jj += tile)
                for (int i = ii; i < Math.min(m,ii+tile); i++)
                    for (int t = kk; t < Math.min(k,kk+tile); t++)
                        for (int j = jj; j < Math.min(n,jj+tile); j++)
                            c[i][j] += a[i][t] * b[t][j];
    return c;
}
```

假设矩阵非空、规则且维度兼容、tile 为正数。循环交换使 b 的行访问更连续；边界用 min 处理。这个 CPU 示例只表达 tiling，不代表 GPU 实际最优布局。

GPU block 需要合作加载数据，等待共享内存就绪，在寄存器或矩阵指令中累加，最后合并写出。边缘 tile 必须 mask 越界元素。

## 26.5 Tile 不是越大越好

```java title="cs336/TileResources.java"
public record TileResources(long sharedBytes,
    int registersPerThread, int threadsPerBlock) {}
```

增加 tile 能增加数据复用，但会占用更多寄存器和共享内存，可能降低同时驻留的 block 数，甚至发生寄存器 spilling。Occupancy 指活跃 warp 相对硬件支持上限的比例；高 occupancy 不等于高性能，过低则可能难以隐藏访存延迟。

合并访存（coalescing）同样重要：一个 warp 的线程访问相邻地址，通常比访问散乱地址需要更少内存事务。第十章的 stride 并不只是数学抽象。

## 26.6 Triton 的编程模型

Triton 用 program instance 表达一块并行运算。用 Java 描述相同的逻辑契约：

```java title="cs336/ElementwiseProgram.java"
interface ElementwiseProgram {
    void execute(int programId, DeviceBuffer x,
                 DeviceBuffer y, int length);
}
```

实际 Triton kernel 使用 Python DSL。这个最小向量加法示例展示真实的 mask 与 program id（需安装兼容 Triton 和 GPU 后端）：

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x, y, out, n: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    a = tl.load(x + i, mask=valid, other=0)
    b = tl.load(y + i, mask=valid, other=0)
    tl.store(out + i, a + b, mask=valid)
```

调用方使用 `grid=(triton.cdiv(n, BLOCK),)` 启动。Java 仍然负责后端接口、形状和生命周期；Triton 是真正的设备 kernel 语言。不能把 Java 伪代码宣称为 Triton 实现。

## 26.7 Fusion：保住中间结果

```java
DeviceTensor fusedSwiGLU(DeviceTensor up, DeviceTensor gate) {
    return backend.fusedElementwise(up, gate,
        (u, g) -> u * silu(g));
}
```

这个 lambda 是规格而不是可被任意 GPU 后端编译的 JVM lambda。融合 SiLU 与逐元素乘法可以避免把激活 gate 写回全局内存。反向需要保存或重算 gate，要同时评估训练和推理两条路径。

## 26.8 Benchmark 必须先证明正确

```java title="cs336/BenchmarkResult.java"
public record BenchmarkResult(double medianMs, double p95Ms,
    long peakAllocatedBytes) {}
```

预热排除首次编译；使用 GPU events 或明确同步测量；保持输入尺寸、dtype、batch 不变；多次执行记录中位数和尾部。测试边缘 tile、不同 stride、极值和 backward 的梯度误差。先对照 CPU 或可信框架参考，再报告性能。不要将异步提交时间当作执行时间。

下一章：直接消除朴素 Attention 最大的中间张量。不是减少数学运算，而是改变 IO。

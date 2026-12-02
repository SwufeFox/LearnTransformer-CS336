---
title: 'GPU 慢在等待数据，不只慢在计算'
subtitle: 'GPU、Tiling 与 Kernel Fusion'
description: '从主机提交到片上复用，解释线程块、矩阵算子、Triton 和正确的性能测量。'
---

上一章我们画出了 Roofline 的理论屋顶：算术强度高时看算力上限，强度低时全卡在内存带宽。

这一章把那条屋顶落到真实硬件上：看看 GPU 究竟是如何调度线程和搬运数据的，以及为什么 Tiling 与 Kernel Fusion 能让代码真正逼近硬件上限。

## 26.1 Java 不会自动变成 GPU 程序

先把主机与设备的协作边界写进一个强类型接口：

```java title="cs336/DeviceBackend.java"
public interface DeviceBackend {

    DeviceTensor matmul(DeviceTensor a, DeviceTensor b);

    DeviceTensor add(DeviceTensor a, DeviceTensor b);

    void synchronize();
}
```

在这套架构里，主机侧的 JVM 只负责组织模型拓扑、校验形状和提交计算任务；真正执行数学运算的，是跑在加速卡上的设备 kernel（后端可以对接 CUDA、HIP 或其他设备运行时）。普通的 Java `for` 循环本身并不会被自动翻译成高效的 GPU kernel。

还要留意异步执行的特点：像 `matmul`、`add` 这类提交操作通常是异步入队的，Java 方法返回了，并不代表 GPU 已经算完。只要前一个算子的输出还留在设备显存上，下一个算子就能直接在设备上接着消费它，完全不必每走一步都调用 `synchronize()` 把 CPU 拦下来等待。

## 26.2 内存层级

为什么不能把所有数据都老老实实放在同一块内存里？看一下从主机到计算核心的存储地图：

```mermaid title="简化 GPU 内存层级"
flowchart TD
  A["CPU / 主机内存"] -->|PCIe 或设备互联| B["GPU 全局内存 HBM/GDDR"]
  B --> C["L2 Cache"]
  C --> D["SM: 共享内存 / L1"]
  D --> E["线程寄存器"]
  E --> F["计算单元 / 矩阵指令"]
```

这张图里藏着一条硬约束：越靠近计算单元的存储，访问延迟越低、带宽越高，但容量也越小。大块头的模型权重只能驻留在全局内存（HBM/GDDR）里，而速度飞快的片上内存（共享内存与寄存器）专门用来做短期的数据复用。

在执行组织上，以 CUDA 为例：线程被打包成一个个 block，由 SM（Streaming Multiprocessor）调度执行；NVIDIA GPU 上一个 warp 通常包含 32 个线程。

同一 block 内的线程可以通过共享内存交换数据、借助同步屏障相互等待，但不同 block 之间不能假设可以任意相互同步。TPU 等其他加速器虽然执行与存储结构各不相同，但核心矛盾一致——同样需要精心协调片外数据搬运与片上矩阵计算。

## 26.3 从朴素 GEMM 到 Tiling

回到最基础的三重循环矩阵乘法，看看不加思考地访问全局内存会发生什么：

```java
for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
        float sum = 0;
        for (int k = 0; k < K; k++) {
            sum += a.get(i, k) * b.get(k, j);
        }
        c.set(i, j, sum);
    }
}
```

输出矩阵 `C` 的同一行会反复用到 `A` 的同一行，同一列会反复用到 `B` 的同一列。如果每算一步 `sum += ...` 都重新去全局内存里把数读一遍，实际产生的 HBM 流量会远远甩开上一章算出的理论下界。

解决办法叫 **Tiling（分块）**——把输出矩阵切成一个个规整的小方块（tile），沿着归约维 `K` 一段一段把输入搬进片上复用：

```java title="cs336/TileShape.java"
public record TileShape(int rows, int cols, int reduction) {
}

TileShape tile = new TileShape(64, 64, 32);
```

按这个尺寸划分，一个 `64 × 64` 的输出 tile，是由若干组 `64 × 32` 的 `A` 分块和 `32 × 64` 的 `B` 分块接力乘加出来的：

```mermaid title="沿 K 轴累加 C tile"
flowchart LR
  A["A tile 64×32"] --> C["64×64 accumulator"]
  B["B tile 32×64"] --> C
  C --> D["下一 K tile"] --> C
  C --> E["写回最终 C"]
```

算一笔局部复用账：单次 tile 乘加的运算量大约是 `262144` FLOPs（`2 × 64 × 64 × 32`），而输入 BF16 数据总共 `8192` 字节。如果只统计这一小步的输入搬运，局部算术强度就已经达到了 `32 FLOPs/byte`。当然，完整 GEMM 的总账还要把最终结果写回以及跨 tile 重复读取的开销一并算上。

## 26.4 一个 CPU 参考实现

在看 GPU 的块级执行之前，先用一段纯 Java 代码把分块遍历的索引逻辑写清楚：

```java title="cs336/TiledReference.java"
static float[][] matmul(float[][] a, float[][] b, int tile) {
    int m = a.length;
    int k = b.length;
    int n = b[0].length;
    float[][] c = new float[m][n];

    for (int ii = 0; ii < m; ii += tile) {
        for (int kk = 0; kk < k; kk += tile) {
            for (int jj = 0; jj < n; jj += tile) {
                for (int i = ii; i < Math.min(m, ii + tile); i++) {
                    for (int t = kk; t < Math.min(k, kk + tile); t++) {
                        for (int j = jj; j < Math.min(n, jj + tile); j++) {
                            c[i][j] += a[i][t] * b[t][j];
                        }
                    }
                }
            }
        }
    }

    return c;
}
```

这里假设矩阵非空、形状规则且维度兼容，`tile` 为正数。注意内层循环特意把 `j` 放在最里面，这是为了顺着行主序连续访问 `b[t][j]`，而 `Math.min` 则负责兜住矩阵尺寸不能被 `tile` 整除时的边界。这段 CPU 代码只用来表达分块遍历本身，并不代表 GPU 上实际最优的布局。

在真正的 GPU 上，一个 block 里的线程要协作把 `A` 和 `B` 的当前 tile 搬进共享内存，等全体线程同步就绪后，再在寄存器或硬件矩阵指令里完成累加，最后把结果合并写回全局内存；遇到边缘不足一个完整 tile 时，还得靠 mask 拦住越界访问。

## 26.5 Tile 不是越大越好

既然分块能提升数据复用，是不是把 tile 越做越大就行了？并不是，SM 上的片上资源总量是有硬上限的：

```java title="cs336/TileResources.java"
public record TileResources(
        long sharedBytes,
        int registersPerThread,
        int threadsPerBlock) {
}
```

调大 tile 时，通常会立刻撞上三个现实权衡：

- **片上资源与 Spilling**：更大的 tile 会占用更多共享内存和寄存器，导致同一个 SM 上能同时驻留的 block 数量减少；一旦寄存器实在装不下，还会发生寄存器 spilling（把溢出变量倒回慢速内存）。
- **Occupancy（占用率）**：Occupancy 指的是活跃 warp 数量相对于硬件上限的比例。高 occupancy 并不自动意味着高性能，但如果低到一定程度，硬件就没有足够的替补 warp 用来隐藏访存延迟。
- **合并访存（Coalescing）**：当一个 warp 里的线程同时访问相邻的连续内存地址时，硬件能把它们合并成很少的内存事务；如果访问地址散乱跳跃，带宽就会浪费在大量零碎事务上。回头看第十章讲过的 `stride`，它不只是数学抽象，直接决定 GPU 能不能把一次次读取合并起来。

## 26.6 Triton 的编程模型

直接手写底层线程级内核去管共享内存偏移与同步，心智负担极重。Triton 提供了一个更高层的视角：用「program instance」去描述一整块并行运算。在 Java 里，它的逻辑契约长这样：

```java title="cs336/ElementwiseProgram.java"
interface ElementwiseProgram {

    void execute(int programId, DeviceBuffer x, DeviceBuffer y, int length);
}
```

而实际编写 Triton kernel 时用的是 Python DSL。下面这个最小向量加法示例展示了真实的越界 `mask` 和 `program_id`（运行需安装兼容的 Triton 与 GPU 后端）：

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

调用方通过 `grid=(triton.cdiv(n, BLOCK),)` 发射对应数量的程序实例。清楚边界在哪里非常重要：Java 侧负责后端接口、形状校验与生命周期管理，Triton 才是真正编译到设备上的 kernel 语言，绝不能把 Java 伪代码宣称为 Triton 实现。

## 26.7 Fusion：保住中间结果

有了片上寄存器和 kernel 视角，上一章提到的算子融合（Kernel Fusion）也就有了具体落点：只要不让中间张量落地回 HBM，就能直接砍掉多余的内存流量。

```java
DeviceTensor fusedSwiGLU(DeviceTensor up, DeviceTensor gate) {
    return backend.fusedElementwise(
            up,
            gate,
            (u, g) -> u * silu(g));
}
```

注意这里的 lambda 只是一个规格表达，并不代表任意 JVM lambda 都能被某个 GPU 后端直接编译。通过把 SiLU 与逐元素乘法融进同一个 kernel，算出来的激活值就不必先写回全局内存再读出来。

不过在设计融合时，训练和推理两条路径必须分开盘算：推理算完往前走就行了，训练时反向传播还可能需要保存或者重算中间的 `gate`。

## 26.8 Benchmark 必须先证明正确

拿到一个优化后的 kernel，千万别急着截图报喜。先把测量结果定义清楚：

```java title="cs336/BenchmarkResult.java"
public record BenchmarkResult(
        double medianMs,
        double p95Ms,
        long peakAllocatedBytes) {
}
```

写完 kernel 后，按以下顺序做验证与压测，才不容易自己骗自己：

- **先验正确性**：拿 CPU 参考实现或可信框架做对照，专门测试边缘非整除 tile、不同 `stride`、极端数值以及反向传播梯度误差——绝不能以「能跑通」作为正确性证据。
- **排掉冷启动并显式同步**：先做预热（warmup）排除首次编译开销；用 GPU events 或显式 `synchronize()` 测量真实耗时，切忌把异步提交调用的返回时间当成执行时间。
- **控制变量并看分布**：保持输入尺寸、`dtype` 与 batch 不变，多次执行记录中位数（`medianMs`）和尾部耗时（`p95Ms`），同时盯住 `peakAllocatedBytes`。

下一章：直接消除朴素 Attention 最大的中间张量——不是减少数学运算，而是彻底改写它的 IO 顺序。

# GEMM from Scratch

从零开始学习高性能 CUDA GEMM（通用矩阵乘法）优化，目标硬件为 **NVIDIA H100** GPU。

> 英文文档：[README_en.md](README_en.md)

---

## 项目文件说明

| 文件 | 用途 |
|---|---|
| `include/utils.cuh` | `CHECK_CUDA` / `CHECK_CUBLAS` 错误检查宏、`CudaTimer` 计时器、矩阵工具函数、正确性验证 |
| `src/kernels/naive.cu` | 基准实现：每个线程计算一个输出元素，无任何优化 |
| `src/kernels/user_kernels.cu` | **你的实现区域** —— v1 / v2 / v3 三个 kernel 骨架 |
| `src/main.cu` | benchmark 主程序：warmup、计时、正确性验证、CSV 输出 |
| `scripts/plot.py` | 读取 CSV，绘制 TFLOPS / 延迟 vs 矩阵尺寸折线图 |
| `Makefile` | 一键编译与运行 |

---

## 快速开始

```bash
# 编译
make

# 运行完整 benchmark（方阵尺寸 256 → 4096）
make run

# 绘图（需要 matplotlib：pip install matplotlib）
make plot
```

执行后生成：
- `results/benchmark.csv` —— 原始数据
- `results/benchmark_tflops.png` —— TFLOPS 性能图
- `results/benchmark_latency.png` —— 延迟图

---

## 实现自己的 Kernel

### 第一步 —— 编写 kernel

打开 [src/kernels/user_kernels.cu](src/kernels/user_kernels.cu)，找到你想实现的 kernel（如 `gemm_v1_kernel`），填写 `TODO` 部分。每个 kernel 都附有详细的实现思路注释。

### 第二步 —— 启用 kernel

打开 [src/kernels/user_kernels.cuh](src/kernels/user_kernels.cuh)，将对应的开关从 `0` 改为 `1`：

```cpp
#define ENABLE_KERNEL_V1  1   // 原来是 0
```

### 第三步 —— 重新编译并测试

```bash
make
make run
```

benchmark 会自动完成：
1. **正确性验证** —— 与 cuBLAS 结果进行逐元素比对。
2. **性能测量** —— warmup 预热后，多次运行取平均值，同时报告时间（ms）和 TFLOPS。
3. **写入 CSV 并绘图** —— 你的 kernel 会出现在折线图的新曲线上。

---

## 优化路线图

### Kernel v1 —— 共享内存 Tiling

**核心问题：** 朴素 kernel 中，A 和 B 的同一元素会被全局内存反复加载，带宽成为瓶颈。

**优化思路：** 将矩阵划分为 `TILE_SIZE × TILE_SIZE` 的分块，每次将一块 A 和一块 B 加载到共享内存，再由 block 内所有线程共同复用这份数据。

**关键要点：**
- 声明 `__shared__ float As[T][T], Bs[T][T];`
- 遍历 K 方向的分块，每个线程负责加载一个元素到共享内存
- 计算前 `__syncthreads()`，计算后 `__syncthreads()`
- 处理矩阵尺寸不整除 TILE_SIZE 的边界情况

**预期收益：** 全局内存访问量从 `O(M·N·K)` 降至 `O(M·N·K / TILE_SIZE)`，大矩阵加速效果显著。

---

### Kernel v2 —— 线程粗化 + 向量化访存

**核心问题：** 每个线程只算一个输出元素时，寄存器利用率低，访存指令占比高。

**优化思路：** 让每个线程计算 `TM × TN` 个输出元素（寄存器分块），同时用 `float4` 进行 128-bit 向量化加载。

**关键要点：**
- 每个线程维护寄存器数组 `float acc[TM][TN]`
- 外积更新：`acc[m][n] += a_reg[m] * b_reg[n]`
- 用 `reinterpret_cast<float4*>` 进行向量化加载（需 16 字节对齐）
- 调整 `BM`、`BN`、`BK`、`TM`、`TN` 以获得最优 occupancy

**预期收益：** 算术强度显著提升，共享内存读写次数减少，吞吐量大幅提高。

---

### Kernel v3 —— 双缓冲 / Warp 级优化 / Tensor Core

从以下方向选择一种或组合实现：

**方向 A —— 软件流水线（双缓冲）：**
- 分配两个共享内存缓冲区，在计算当前分块的同时预取下一分块
- 使用 `__pipeline_memcpy_async`（CUDA 11+）实现异步拷贝，隐藏内存延迟

**方向 B —— WMMA / Tensor Core（H100 FP16）：**
```cpp
#include <mma.h>
using namespace nvcuda::wmma;
fragment<matrix_a, 16,16,16, half, row_major> a_frag;
fragment<matrix_b, 16,16,16, half, row_major> b_frag;
fragment<accumulator, 16,16,16, float> c_frag;
fill_fragment(c_frag, 0.0f);
load_matrix_sync(a_frag, A_ptr, lda);
load_matrix_sync(b_frag, B_ptr, ldb);
mma_sync(c_frag, a_frag, b_frag, c_frag);
store_matrix_sync(C_ptr, c_frag, ldc, mem_row_major);
```
H100 FP16 Tensor Core 理论峰值吞吐量：**~3958 TFLOPS**。

**方向 C —— Warp 级分块：**
- 将 thread block 的分块进一步拆解为 warp 级分块，使每个 warp 的累加器常驻寄存器，减少共享内存 bank conflict。

**预期收益：** 经过仔细调优后可逼近 cuBLAS 的性能。

---

## Benchmark 命令行参数

```
./benchmark [选项]

  --sizes  N1,N2,...     逗号分隔的方阵尺寸列表（默认：256,512,1024,2048,4096）
  --warmup W             计时前的预热轮数（默认：3）
  --runs   R             计时轮数，取平均值上报（默认：10）
  --output FILE          CSV 输出路径（默认：results/benchmark.csv）
  --debug                打印矩阵内容（仅对 size <= 16 生效）
  --verify SIZE          正确性验证使用的矩阵尺寸（默认：--sizes 列表中的第一个值）
  --help                 显示帮助信息
```

### 常用命令速查

```bash
# 快速跑（更少尺寸、更少迭代）
make run-quick

# 调试模式：打印 8×8 的 A、B、C 矩阵
make run-debug

# 自定义尺寸
./benchmark --sizes 128,256,512 --warmup 5 --runs 20 \
            --output results/custom.csv
python3 scripts/plot.py results/custom.csv
```

---

## 性能参考（H100 SXM，FP32，矩阵尺寸 ~4096）

| 方法 | 大致 TFLOPS |
|---|---|
| cuBLAS（性能天花板） | ~77 TFLOPS |
| 朴素实现（每线程一元素） | ~0.5 TFLOPS |
| 共享内存 Tiling（v1） | ~10–20 TFLOPS |
| 线程粗化（v2） | ~30–50 TFLOPS |
| 双缓冲 / Tensor Core（v3） | ~50–80 TFLOPS |

*（实际数值受矩阵尺寸、精度和调参影响。）*

---

## 项目结构

```
GEMM_from_scratch/
├── Makefile
├── README.md               ← 主文档（中文）
├── README_en.md            ← English version
├── include/
│   └── utils.cuh
├── src/
│   ├── main.cu
│   └── kernels/
│       ├── naive.cuh
│       ├── naive.cu
│       ├── user_kernels.cuh    ← 在这里打开 ENABLE_KERNEL_Vx 开关
│       └── user_kernels.cu     ← 在这里编写你的 kernel
├── scripts/
│   └── plot.py
└── results/
    └── benchmark.csv           （由 make run 生成）
```

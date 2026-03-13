# GEMM from Scratch

A hands-on project for learning high-performance CUDA GEMM (General Matrix Multiply) optimisation, targeting the **NVIDIA H100** GPU.

## What's included

| File | Purpose |
|---|---|
| `include/utils.cuh` | `CHECK_CUDA` / `CHECK_CUBLAS` macros, `CudaTimer`, matrix utilities, correctness verifier |
| `src/kernels/naive.cu` | Baseline: one thread per output element, no optimisation |
| `src/kernels/user_kernels.cu` | **Your playground** — three skeleton kernel slots (v1/v2/v3) |
| `src/main.cu` | Benchmark harness: warmup, timing, correctness check, CSV output |
| `scripts/plot.py` | Reads CSV and plots TFLOPS / latency vs matrix size |
| `Makefile` | One-command build & run |

## Quick start

```bash
# Build
make

# Run the full benchmark (256 → 4096, square matrices)
make run

# Plot the results (requires matplotlib)
make plot
```

This produces:
- `results/benchmark.csv` — raw numbers
- `results/benchmark_tflops.png` — performance plot
- `results/benchmark_latency.png` — latency plot

## Implementing your own kernels

### Step 1 — Write the kernel

Open [src/kernels/user_kernels.cu](src/kernels/user_kernels.cu) and fill in the `TODO` section of the kernel you want to implement (e.g. `gemm_v1_kernel`).

### Step 2 — Enable it

Open [src/kernels/user_kernels.cuh](src/kernels/user_kernels.cuh) and flip the flag:

```cpp
#define ENABLE_KERNEL_V1  1   // was 0
```

### Step 3 — Rebuild and test

```bash
make
make run
```

The benchmark will automatically:
1. **Verify correctness** against the cuBLAS reference.
2. **Measure performance** (warmup + average over multiple runs).
3. **Append your kernel's line** to the CSV and the plot.

---

## Suggested optimisation roadmap

### Kernel v1 — Shared Memory Tiling

**Concept:** The naive kernel re-loads the same elements of A and B from global memory for every output element.  Load a `TILE_SIZE × TILE_SIZE` tile into shared memory once and reuse it for all outputs in the tile.

**Key ideas:**
- `__shared__ float As[T][T], Bs[T][T];`
- Loop over K-tiles; each thread loads one element into shared memory.
- `__syncthreads()` before computing, `__syncthreads()` after.
- Handles non-multiple sizes with boundary checks.

**Expected gain:** Large reduction in global memory traffic; noticeable speedup for large matrices.

---

### Kernel v2 — Thread Coarsening + Vectorised Loads

**Concept:** Instead of one thread per output element, let each thread compute a `TM × TN` sub-tile.  Combine with `float4` loads to reduce instruction count.

**Key ideas:**
- Each thread accumulates into a `float acc[TM][TN]` register array.
- Outer-product update: `acc[m][n] += a_reg[m] * b_reg[n]`
- Use `reinterpret_cast<float4*>` for 128-bit loads (requires 16-byte alignment).
- Tune `BM`, `BN`, `BK`, `TM`, `TN` for best occupancy.

**Expected gain:** Higher arithmetic intensity; registers replace repeated shared-memory reads.

---

### Kernel v3 — Double Buffering / Warp-Level / Tensor Cores

Pick one or combine:

**A — Software pipelining (double buffering):**
- Allocate two shared-memory buffers; prefetch the next tile while computing the current one.
- Use `__pipeline_memcpy_async` (CUDA 11+) for asynchronous copies.

**B — WMMA / Tensor Cores (H100 FP16):**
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
H100 peak FP16 Tensor Core throughput: **~3958 TFLOPS**.

---

## Benchmark options

```
./benchmark [OPTIONS]

  --sizes  N1,N2,...     Comma-separated square matrix sizes
                         (default: 256,512,1024,2048,4096)
  --warmup W             Warmup iterations before timing  (default: 3)
  --runs   R             Timed iterations, average reported (default: 10)
  --output FILE          CSV output path (default: results/benchmark.csv)
  --debug                Print matrix contents (only for size <= 16)
  --verify SIZE          Matrix size to use for the correctness check
                         (default: first size in --sizes)
  --help                 Show this message
```

### Useful one-liners

```bash
# Quick run with fewer sizes
make run-quick

# Debug: print A, B, C for an 8×8 problem
make run-debug

# Custom sizes
./benchmark --sizes 128,256,512 --warmup 5 --runs 20 \
            --output results/custom.csv
python3 scripts/plot.py results/custom.csv
```

---

## Performance reference (H100 SXM, FP32)

| Method | ~4096 TFLOPS |
|---|---|
| cuBLAS | ~77 TFLOPS |
| Naive (1 thread/elem) | ~0.5 TFLOPS |
| Shared memory tiling (v1) | ~10–20 TFLOPS |
| Thread coarsening (v2) | ~30–50 TFLOPS |
| Double buffer / Tensor Core (v3) | 50–80 TFLOPS |

*(Actual numbers depend on matrix size, precision, and tuning.)*

---

## Project structure

```
GEMM_from_scratch/
├── Makefile
├── README.md
├── README_en.md
├── include/
│   └── utils.cuh
├── src/
│   ├── main.cu
│   └── kernels/
│       ├── naive.cuh
│       ├── naive.cu
│       ├── user_kernels.cuh    ← flip ENABLE_KERNEL_Vx here
│       └── user_kernels.cu     ← write your kernels here
├── scripts/
│   └── plot.py
└── results/
    └── benchmark.csv           (generated by make run)
```

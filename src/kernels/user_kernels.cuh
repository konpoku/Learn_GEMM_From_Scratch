#pragma once

#include <cuda_runtime.h>

// ============================================================
// User Kernel Configuration
//
// Set the corresponding flag to 1 after you have implemented
// the kernel, then recompile with `make`.
// ============================================================

#define ENABLE_KERNEL_V1  0   // Shared Memory Tiling
#define ENABLE_KERNEL_V2  0   // Thread Coarsening / Vectorised Loads
#define ENABLE_KERNEL_V3  0   // Double Buffering / Warp-Level Optimisation


// ============================================================
// Kernel v1 — Shared Memory Tiling
//
// Goal: reduce global memory traffic by loading tiles of A and B
//       into shared memory before computing their partial products.
//
// Suggested steps:
//   1. Define a TILE_SIZE (e.g. 32).
//   2. Allocate __shared__ float As[TILE_SIZE][TILE_SIZE] and Bs[...].
//   3. Loop over tiles: each thread loads one element from A and B
//      into shared memory, then __syncthreads().
//   4. Each thread accumulates the dot product for its tile.
//   5. After all tiles, write acc to C.
//
// Expected speedup: significant reduction in global memory reads
//   from O(M*N*K) down to O(M*N*K / TILE_SIZE).
// ============================================================

void launch_gemm_v1(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream = 0
);


// ============================================================
// Kernel v2 — Thread Coarsening + Vectorised Memory Access
//
// Goal: improve arithmetic intensity and memory bandwidth.
//
// Suggested steps (choose one or combine both):
//   Option A — Thread Coarsening:
//     Each thread computes a TM×TN sub-tile of C (e.g. 4×4 or 8×8).
//     This reuses shared-memory loads across more outputs, reducing
//     the ratio of memory ops to compute ops.
//
//   Option B — Vectorised Loads:
//     Use float4 to load 4 floats at a time from global or shared
//     memory, cutting the number of memory instructions by 4×.
//     Alignment: ensure pointers are 16-byte aligned.
//
//   Combining both is the typical approach used in production kernels.
//
// Expected speedup over v1: notable improvement in compute throughput.
// ============================================================

void launch_gemm_v2(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream = 0
);


// ============================================================
// Kernel v3 — Double Buffering / Warp-Level Optimisation
//
// Goal: hide memory latency and push close to hardware limits.
//
// Suggested approaches (pick one or combine):
//
//   Option A — Software Pipelining / Double Buffering:
//     Prefetch the *next* tile into a second shared-memory buffer
//     while computing the *current* tile with __pipeline_memcpy_async
//     (CUDA 11+) or manual double-buffering.
//     This overlaps memory latency with arithmetic.
//
//   Option B — Warp-Level Matrix Multiply (WMMA / Tensor Cores):
//     H100 supports FP16 Tensor Cores via WMMA or PTX mma instructions.
//     Steps:
//       - Cast A and B to __half.
//       - Use nvcuda::wmma::fragment and wmma::mma_sync.
//       - Tile size must match the supported fragment shape (e.g. 16×16×16).
//     Peak FP16 Tensor Core throughput on H100: ~3958 TFLOPS.
//
//   Option C — Warp Tiling:
//     Decompose the thread-block tile further into warp-level tiles,
//     so each warp's accumulators stay in registers, minimising
//     shared-memory bank conflicts.
//
// Expected: approaching cuBLAS performance with careful tuning.
// ============================================================

void launch_gemm_v3(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream = 0
);

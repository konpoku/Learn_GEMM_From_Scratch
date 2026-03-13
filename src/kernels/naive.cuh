#pragma once

#include <cuda_runtime.h>

// ============================================================
// Naive (Baseline) GEMM Kernel
//
// Computes: C = alpha * A * B + beta * C
//   A : M × K  (row-major, leading dimension lda = K)
//   B : K × N  (row-major, leading dimension ldb = N)
//   C : M × N  (row-major, leading dimension ldc = N)
//
// Strategy: one CUDA thread per output element.
//   No shared memory, no vectorised loads — intentionally unoptimised.
// ============================================================

void launch_gemm_naive(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream = 0
);

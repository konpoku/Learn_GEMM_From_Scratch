#include "naive.cuh"

// ============================================================
// Kernel: one thread computes one element of C
// ============================================================

__global__ void gemm_naive_kernel(
    int M, int N, int K,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* C, int ldc)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[row * lda + k] * B[k * ldb + col];
    }

    C[row * ldc + col] = alpha * acc + beta * C[row * ldc + col];
}

// ============================================================
// Launch wrapper
// ============================================================

void launch_gemm_naive(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream)
{
    // 32×32 thread block — covers one 32×32 tile of C
    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);

    gemm_naive_kernel<<<grid, block, 0, stream>>>(
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

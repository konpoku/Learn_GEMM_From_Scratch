#include "user_kernels.cuh"
#include <stdio.h>

// ============================================================
// How to use this file
// ============================================================
//
//  1. Implement your kernel below (or in a separate .cu file
//     you include/link into the build).
//
//  2. Set the matching ENABLE_KERNEL_Vx flag to 1 in
//     user_kernels.cuh.
//
//  3. Recompile:  make
//
//  4. Run benchmark:  make run
//     The benchmark will automatically verify correctness
//     against cuBLAS and report your TFLOPS.
//
// ============================================================


// ============================================================
// Kernel v1 — Shared Memory Tiling
// ============================================================

#if ENABLE_KERNEL_V1

#define TILE_SIZE_V1 32

__global__ void gemm_v1_kernel(
    int M, int N, int K,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* C, int ldc)
{
    // TODO: implement shared memory tiled GEMM
    //
    // Skeleton:
    //
    //   __shared__ float As[TILE_SIZE_V1][TILE_SIZE_V1];
    //   __shared__ float Bs[TILE_SIZE_V1][TILE_SIZE_V1];
    //
    //   int row = blockIdx.y * TILE_SIZE_V1 + threadIdx.y;
    //   int col = blockIdx.x * TILE_SIZE_V1 + threadIdx.x;
    //   float acc = 0.0f;
    //
    //   for (int t = 0; t < (K + TILE_SIZE_V1 - 1) / TILE_SIZE_V1; t++) {
    //       // Load tile of A
    //       int a_col = t * TILE_SIZE_V1 + threadIdx.x;
    //       As[threadIdx.y][threadIdx.x] = (row < M && a_col < K)
    //                                      ? A[row * lda + a_col] : 0.0f;
    //       // Load tile of B
    //       int b_row = t * TILE_SIZE_V1 + threadIdx.y;
    //       Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N)
    //                                      ? B[b_row * ldb + col] : 0.0f;
    //       __syncthreads();
    //
    //       for (int k = 0; k < TILE_SIZE_V1; k++)
    //           acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    //       __syncthreads();
    //   }
    //
    //   if (row < M && col < N)
    //       C[row * ldc + col] = alpha * acc + beta * C[row * ldc + col];
    (void)M; (void)N; (void)K; (void)alpha; (void)A; (void)lda;
    (void)B; (void)ldb; (void)beta; (void)C; (void)ldc;
}

void launch_gemm_v1(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream)
{
    dim3 block(TILE_SIZE_V1, TILE_SIZE_V1);
    dim3 grid((N + TILE_SIZE_V1 - 1) / TILE_SIZE_V1,
              (M + TILE_SIZE_V1 - 1) / TILE_SIZE_V1);
    gemm_v1_kernel<<<grid, block, 0, stream>>>(
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

#else   // ENABLE_KERNEL_V1

void launch_gemm_v1(int, int, int, float, const float*, int,
                    const float*, int, float, float*, int, cudaStream_t)
{
    // Not yet enabled — set ENABLE_KERNEL_V1 1 in user_kernels.cuh
}

#endif  // ENABLE_KERNEL_V1


// ============================================================
// Kernel v2 — Thread Coarsening / Vectorised Memory Access
// ============================================================

#if ENABLE_KERNEL_V2

// TODO: define your tile sizes here
#define TILE_SIZE_V2  32
#define THREAD_TILE_M  4   // each thread computes THREAD_TILE_M rows
#define THREAD_TILE_N  4   // each thread computes THREAD_TILE_N cols

__global__ void gemm_v2_kernel(
    int M, int N, int K,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* C, int ldc)
{
    // TODO: implement thread-coarsened (and optionally vectorised) GEMM
    //
    // High-level outline:
    //
    //   Each thread owns a THREAD_TILE_M × THREAD_TILE_N register tile.
    //   The thread block owns a BM × BN shared-memory tile (BM = block_dim_y
    //   * THREAD_TILE_M, BN = block_dim_x * THREAD_TILE_N).
    //
    //   float acc[THREAD_TILE_M][THREAD_TILE_N] = {0};
    //
    //   for each K-tile:
    //       load BM × BK tile of A into shared memory
    //       load BK × BN tile of B into shared memory
    //       __syncthreads();
    //       for k in [0, BK):
    //           load THREAD_TILE_M elements from A smem into registers (a_reg[])
    //           load THREAD_TILE_N elements from B smem into registers (b_reg[])
    //           outer-product update: acc[m][n] += a_reg[m] * b_reg[n]
    //       __syncthreads();
    //
    //   write acc to global C with alpha/beta scaling

    (void)M; (void)N; (void)K; (void)alpha; (void)A; (void)lda;
    (void)B; (void)ldb; (void)beta; (void)C; (void)ldc;
}

void launch_gemm_v2(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream)
{
    // TODO: adjust grid/block dimensions to match your tiling strategy
    dim3 block(TILE_SIZE_V2 / THREAD_TILE_N, TILE_SIZE_V2 / THREAD_TILE_M);
    dim3 grid((N + TILE_SIZE_V2 - 1) / TILE_SIZE_V2,
              (M + TILE_SIZE_V2 - 1) / TILE_SIZE_V2);
    gemm_v2_kernel<<<grid, block, 0, stream>>>(
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

#else   // ENABLE_KERNEL_V2

void launch_gemm_v2(int, int, int, float, const float*, int,
                    const float*, int, float, float*, int, cudaStream_t)
{
    // Not yet enabled — set ENABLE_KERNEL_V2 1 in user_kernels.cuh
}

#endif  // ENABLE_KERNEL_V2


// ============================================================
// Kernel v3 — Double Buffering / Warp-Level Optimisation
// ============================================================

#if ENABLE_KERNEL_V3

__global__ void gemm_v3_kernel(
    int M, int N, int K,
    float alpha,
    const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta,
    float* C, int ldc)
{
    // TODO: implement your advanced kernel here.
    //
    // Suggested starting point for double buffering:
    //
    //   __shared__ float As[2][BK][BM];   // double-buffered A tile
    //   __shared__ float Bs[2][BK][BN];   // double-buffered B tile
    //   int write_buf = 0, read_buf = 1;
    //
    //   // Prefetch first tile
    //   load_tile(As[write_buf], Bs[write_buf], tile=0);
    //   __syncthreads();
    //
    //   for (int tile = 1; tile < num_tiles; tile++) {
    //       swap(write_buf, read_buf);
    //       // Prefetch next tile into write_buf
    //       async_load_tile(As[write_buf], Bs[write_buf], tile);
    //       // Compute with read_buf
    //       compute_tile(acc, As[read_buf], Bs[read_buf]);
    //       __syncthreads();
    //   }
    //   // Compute last tile
    //   compute_tile(acc, As[read_buf], Bs[read_buf]);
    //
    // For WMMA / Tensor Core path, use:
    //   #include <mma.h>
    //   using namespace nvcuda::wmma;
    //   fragment<matrix_a, 16,16,16, half, row_major> a_frag;
    //   fragment<matrix_b, 16,16,16, half, row_major> b_frag;
    //   fragment<accumulator, 16,16,16, float>         c_frag;
    //   fill_fragment(c_frag, 0.0f);
    //   load_matrix_sync(a_frag, A_ptr, lda);
    //   load_matrix_sync(b_frag, B_ptr, ldb);
    //   mma_sync(c_frag, a_frag, b_frag, c_frag);
    //   store_matrix_sync(C_ptr, c_frag, ldc, mem_row_major);

    (void)M; (void)N; (void)K; (void)alpha; (void)A; (void)lda;
    (void)B; (void)ldb; (void)beta; (void)C; (void)ldc;
}

void launch_gemm_v3(
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc,
    cudaStream_t stream)
{
    // TODO: set appropriate block/grid dimensions
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    gemm_v3_kernel<<<grid, block, 0, stream>>>(
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

#else   // ENABLE_KERNEL_V3

void launch_gemm_v3(int, int, int, float, const float*, int,
                    const float*, int, float, float*, int, cudaStream_t)
{
    // Not yet enabled — set ENABLE_KERNEL_V3 1 in user_kernels.cuh
}

#endif  // ENABLE_KERNEL_V3

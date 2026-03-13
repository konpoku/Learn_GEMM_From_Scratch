// ============================================================
// GEMM Benchmark — main.cu
//
// Usage:
//   ./benchmark [options]
//
// Options:
//   --sizes    256,512,1024,2048,4096   Comma-separated square matrix sizes
//   --warmup   3                        Warmup iterations (not timed)
//   --runs     10                       Timed iterations (average reported)
//   --output   results/benchmark.csv   Output CSV file path
//   --debug                             Print matrices (only for size <= 16)
//   --verify   <size>                   Run correctness check on given size
//                                       (default: first size in --sizes list)
// ============================================================

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "utils.cuh"
#include "kernels/naive.cuh"
#include "kernels/user_kernels.cuh"

// ============================================================
// Configuration defaults
// ============================================================

static const int   DEFAULT_SIZES[]   = {256, 512, 1024, 2048, 4096};
static const int   NUM_DEFAULT_SIZES  = 5;
static const int   DEFAULT_WARMUP     = 3;
static const int   DEFAULT_RUNS       = 10;
static const char* DEFAULT_OUTPUT     = "results/benchmark.csv";
static const int   PRINT_THRESHOLD    = 16;   // max size for --debug printing

// ============================================================
// Argument parsing helpers
// ============================================================

static int* parse_sizes(const char* arg, int* count) {
    // Count commas to determine array length
    int n = 1;
    for (const char* p = arg; *p; p++) if (*p == ',') n++;

    int* arr = (int*)malloc(n * sizeof(int));
    char* buf = strdup(arg);
    char* tok = strtok(buf, ",");
    int i = 0;
    while (tok && i < n) {
        arr[i++] = atoi(tok);
        tok = strtok(NULL, ",");
    }
    free(buf);
    *count = i;
    return arr;
}

// ============================================================
// cuBLAS GEMM wrapper (row-major)
//
// cuBLAS is column-major. The trick: for row-major A[M×K], B[K×N], C[M×N]
//   C = A*B  <==>  C^T = B^T * A^T
// Passing (B, A) to cuBLAS in (m=N, n=M, k=K) order gives us C in
// row-major layout directly.
// ============================================================

static void cublas_gemm(cublasHandle_t handle,
                        int M, int N, int K,
                        float alpha,
                        const float* d_A, int lda,
                        const float* d_B, int ldb,
                        float beta,
                        float* d_C, int ldc)
{
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             d_B, ldb,
                             d_A, lda,
                             &beta,
                             d_C, ldc));
}

// ============================================================
// Benchmark a single kernel for a given size
// Returns average time in ms; -1.0 if kernel is disabled.
// ============================================================

enum KernelID { KERNEL_CUBLAS, KERNEL_NAIVE, KERNEL_V1, KERNEL_V2, KERNEL_V3 };

static float run_benchmark(
    KernelID id,
    cublasHandle_t cublas_handle,
    int M, int N, int K,
    float alpha, float beta,
    const float* d_A, int lda,
    const float* d_B, int ldb,
    float* d_C, int ldc,   // output written here
    int warmup_iters,
    int bench_iters)
{
    // Skip disabled user kernels
    if (id == KERNEL_V1 && !ENABLE_KERNEL_V1) return -1.0f;
    if (id == KERNEL_V2 && !ENABLE_KERNEL_V2) return -1.0f;
    if (id == KERNEL_V3 && !ENABLE_KERNEL_V3) return -1.0f;

    auto run_one = [&]() {
        switch (id) {
        case KERNEL_CUBLAS:
            cublas_gemm(cublas_handle, M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
            break;
        case KERNEL_NAIVE:
            launch_gemm_naive(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
            break;
        case KERNEL_V1:
            launch_gemm_v1(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
            break;
        case KERNEL_V2:
            launch_gemm_v2(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
            break;
        case KERNEL_V3:
            launch_gemm_v3(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
            break;
        }
    };

    // Warmup
    for (int i = 0; i < warmup_iters; i++) run_one();
    CHECK_CUDA(cudaDeviceSynchronize());

    // Timed runs
    CudaTimer timer;
    timer.start();
    for (int i = 0; i < bench_iters; i++) run_one();
    float total_ms = timer.stop();

    return total_ms / bench_iters;
}

// ============================================================
// Correctness verification for a single kernel
// ============================================================

static bool verify_kernel(
    KernelID id,
    cublasHandle_t cublas_handle,
    int M, int N, int K,
    float alpha, float beta,
    const float* d_A, int lda,
    const float* d_B, int ldb,
    float* d_C,        // scratch buffer for the kernel under test
    const float* d_ref_C,  // cuBLAS reference (already computed)
    int ldc,
    bool debug)
{
    const char* names[] = {"cuBLAS", "Naive", "v1", "v2", "v3"};

    // Skip disabled kernels (or cuBLAS — it is the reference)
    if (id == KERNEL_CUBLAS) return true;
    if (id == KERNEL_V1 && !ENABLE_KERNEL_V1) return true;
    if (id == KERNEL_V2 && !ENABLE_KERNEL_V2) return true;
    if (id == KERNEL_V3 && !ENABLE_KERNEL_V3) return true;

    // Zero C then run the kernel once
    CHECK_CUDA(cudaMemset(d_C, 0, (size_t)M * N * sizeof(float)));
    switch (id) {
    case KERNEL_NAIVE:
        launch_gemm_naive(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
        break;
    case KERNEL_V1:
        launch_gemm_v1(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
        break;
    case KERNEL_V2:
        launch_gemm_v2(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
        break;
    case KERNEL_V3:
        launch_gemm_v3(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc);
        break;
    default: break;
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy both results to host and compare
    float* h_ref  = (float*)malloc((size_t)M * N * sizeof(float));
    float* h_test = (float*)malloc((size_t)M * N * sizeof(float));
    CHECK_CUDA(cudaMemcpy(h_ref,  d_ref_C, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_test, d_C,     (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    if (debug && M <= PRINT_THRESHOLD && N <= PRINT_THRESHOLD) {
        print_matrix("Reference (cuBLAS)", h_ref,  M, N);
        print_matrix(names[id],            h_test, M, N);
    }

    bool ok = verify_matrix(h_ref, h_test, M, N);
    free(h_ref);
    free(h_test);
    return ok;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[]) {

    // ---- Parse arguments ----
    int*        sizes        = NULL;
    int         num_sizes    = 0;
    int         warmup       = DEFAULT_WARMUP;
    int         bench_runs   = DEFAULT_RUNS;
    const char* output_file  = DEFAULT_OUTPUT;
    bool        debug        = false;
    int         verify_size  = -1;   // -1 = use first size

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) {
            sizes = parse_sizes(argv[++i], &num_sizes);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            bench_runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_file = argv[++i];
        } else if (strcmp(argv[i], "--debug") == 0) {
            debug = true;
        } else if (strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--sizes N1,N2,...] [--warmup W] [--runs R]\n"
                   "          [--output FILE] [--debug] [--verify SIZE]\n", argv[0]);
            return 0;
        }
    }

    if (num_sizes == 0) {
        sizes = (int*)DEFAULT_SIZES;
        num_sizes = NUM_DEFAULT_SIZES;
    }
    if (verify_size < 0) verify_size = sizes[0];

    // ---- Print configuration ----
    printf("======================================================\n");
    printf("  GEMM Benchmark\n");
    printf("======================================================\n");
    printf("  Sizes   : ");
    for (int i = 0; i < num_sizes; i++) printf("%d%s", sizes[i], i < num_sizes-1 ? ", " : "\n");
    printf("  Warmup  : %d\n", warmup);
    printf("  Runs    : %d\n", bench_runs);
    printf("  Output  : %s\n", output_file);
    printf("  Debug   : %s\n", debug ? "yes" : "no");
    printf("  Kernels : cuBLAS  naive");
    if (ENABLE_KERNEL_V1) printf("  v1");
    if (ENABLE_KERNEL_V2) printf("  v2");
    if (ENABLE_KERNEL_V3) printf("  v3");
    printf("\n");
    printf("======================================================\n\n");

    // ---- GPU info ----
    {
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
        printf("GPU: %s  (SM %d.%d)\n\n", prop.name, prop.major, prop.minor);
    }

    // ---- cuBLAS handle ----
    cublasHandle_t cublas_handle;
    CHECK_CUBLAS(cublasCreate(&cublas_handle));

    // ---- Open CSV file ----
    FILE* csv = fopen(output_file, "w");
    if (!csv) {
        fprintf(stderr, "Cannot open output file: %s\n", output_file);
        return 1;
    }
    fprintf(csv, "size,method,time_ms,tflops\n");

    // ---- alpha / beta for GEMM: C = 1*A*B + 0*C ----
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // ============================================================
    // Correctness verification (single size, before benchmarking)
    // ============================================================
    {
        int M = verify_size, N = verify_size, K = verify_size;
        printf("--- Correctness check  (size=%d) ---\n", M);

        size_t bytes_A = (size_t)M * K * sizeof(float);
        size_t bytes_B = (size_t)K * N * sizeof(float);
        size_t bytes_C = (size_t)M * N * sizeof(float);

        float *h_A = (float*)malloc(bytes_A);
        float *h_B = (float*)malloc(bytes_B);
        srand(42);
        init_matrix_random(h_A, M, K);
        init_matrix_random(h_B, K, N);

        float *d_A, *d_B, *d_C, *d_ref_C;
        CHECK_CUDA(cudaMalloc(&d_A,     bytes_A));
        CHECK_CUDA(cudaMalloc(&d_B,     bytes_B));
        CHECK_CUDA(cudaMalloc(&d_C,     bytes_C));
        CHECK_CUDA(cudaMalloc(&d_ref_C, bytes_C));

        CHECK_CUDA(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

        // Compute reference with cuBLAS
        CHECK_CUDA(cudaMemset(d_ref_C, 0, bytes_C));
        cublas_gemm(cublas_handle, M, N, K, alpha, d_A, K, d_B, N, beta, d_ref_C, N);
        CHECK_CUDA(cudaDeviceSynchronize());

        if (debug && M <= PRINT_THRESHOLD) {
            float *h_ref = (float*)malloc(bytes_C);
            CHECK_CUDA(cudaMemcpy(h_ref, d_ref_C, bytes_C, cudaMemcpyDeviceToHost));
            print_matrix("A", h_A, M, K);
            print_matrix("B", h_B, K, N);
            print_matrix("Reference C (cuBLAS)", h_ref, M, N);
            free(h_ref);
        }

        // Verify each kernel
        struct { KernelID id; const char* name; } kernels[] = {
            {KERNEL_NAIVE, "Naive"},
            {KERNEL_V1,    "v1"},
            {KERNEL_V2,    "v2"},
            {KERNEL_V3,    "v3"},
        };
        for (auto& k : kernels) {
            if (k.id == KERNEL_V1 && !ENABLE_KERNEL_V1) { printf("  %-8s  [skipped]\n", k.name); continue; }
            if (k.id == KERNEL_V2 && !ENABLE_KERNEL_V2) { printf("  %-8s  [skipped]\n", k.name); continue; }
            if (k.id == KERNEL_V3 && !ENABLE_KERNEL_V3) { printf("  %-8s  [skipped]\n", k.name); continue; }

            bool ok = verify_kernel(k.id, cublas_handle, M, N, K, alpha, beta,
                                    d_A, K, d_B, N, d_C, d_ref_C, N, debug);
            printf("  %-8s  %s\n", k.name, ok ? "PASS" : "FAIL");
        }

        free(h_A); free(h_B);
        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
        CHECK_CUDA(cudaFree(d_ref_C));
        printf("\n");
    }

    // ============================================================
    // Performance benchmark sweep
    // ============================================================
    printf("%-8s  %-10s  %10s  %10s\n", "Size", "Method", "Time(ms)", "TFLOPS");
    printf("--------------------------------------------------\n");

    struct { KernelID id; const char* name; } bench_kernels[] = {
        {KERNEL_CUBLAS, "cuBLAS"},
        {KERNEL_NAIVE,  "Naive"},
        {KERNEL_V1,     "v1"},
        {KERNEL_V2,     "v2"},
        {KERNEL_V3,     "v3"},
    };

    for (int si = 0; si < num_sizes; si++) {
        int S = sizes[si];
        int M = S, N = S, K = S;
        size_t bytes_A = (size_t)M * K * sizeof(float);
        size_t bytes_B = (size_t)K * N * sizeof(float);
        size_t bytes_C = (size_t)M * N * sizeof(float);

        float *d_A, *d_B, *d_C;
        CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
        CHECK_CUDA(cudaMalloc(&d_B, bytes_B));
        CHECK_CUDA(cudaMalloc(&d_C, bytes_C));

        // Initialise A and B with random data on the host, copy to device
        float *h_A = (float*)malloc(bytes_A);
        float *h_B = (float*)malloc(bytes_B);
        srand(12345 + si);
        init_matrix_random(h_A, M, K);
        init_matrix_random(h_B, K, N);
        CHECK_CUDA(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));
        free(h_A); free(h_B);

        for (auto& k : bench_kernels) {
            float time_ms = run_benchmark(k.id, cublas_handle,
                                          M, N, K, alpha, beta,
                                          d_A, K, d_B, N, d_C, N,
                                          warmup, bench_runs);
            if (time_ms < 0.0f) continue;  // disabled

            double tflops = compute_tflops(M, N, K, time_ms);
            printf("%-8d  %-10s  %10.3f  %10.3f\n", S, k.name, time_ms, tflops);
            fprintf(csv, "%d,%s,%.6f,%.6f\n", S, k.name, time_ms, tflops);
        }

        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
        printf("\n");
    }

    fclose(csv);
    printf("\nResults saved to: %s\n", output_file);

    CHECK_CUBLAS(cublasDestroy(cublas_handle));

    if (sizes != (int*)DEFAULT_SIZES) free(sizes);
    return 0;
}

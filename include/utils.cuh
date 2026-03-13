#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ============================================================
// Error Checking Macros
// ============================================================

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(err));                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CHECK_CUBLAS(call)                                                      \
    do {                                                                        \
        cublasStatus_t status = (call);                                         \
        if (status != CUBLAS_STATUS_SUCCESS) {                                  \
            fprintf(stderr, "[cuBLAS ERROR] %s:%d  status=%d\n",               \
                    __FILE__, __LINE__, (int)status);                            \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ============================================================
// CUDA Event Timer
// ============================================================

struct CudaTimer {
    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    CudaTimer() {
        CHECK_CUDA(cudaEventCreate(&start_event));
        CHECK_CUDA(cudaEventCreate(&stop_event));
    }

    ~CudaTimer() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start() {
        CHECK_CUDA(cudaEventRecord(start_event));
    }

    // Returns elapsed time in milliseconds
    float stop() {
        CHECK_CUDA(cudaEventRecord(stop_event));
        CHECK_CUDA(cudaEventSynchronize(stop_event));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start_event, stop_event));
        return ms;
    }
};

// ============================================================
// Performance Utilities
// ============================================================

// For GEMM C = A*B with A[M×K], B[K×N], C[M×N]:
//   FLOPs = 2 * M * N * K  (one multiply + one add per inner-product term)
inline double compute_tflops(int M, int N, int K, double time_ms) {
    double flops = 2.0 * (double)M * (double)N * (double)K;
    return flops / (time_ms * 1e9);   // time_ms -> seconds: *1e-3; TFLOPS: /1e12
}

// ============================================================
// Matrix Utilities
// ============================================================

inline void init_matrix_random(float* mat, int rows, int cols,
                                float low = -1.0f, float high = 1.0f) {
    for (int i = 0; i < rows * cols; i++) {
        mat[i] = low + (high - low) * ((float)rand() / (float)RAND_MAX);
    }
}

inline void init_matrix_zero(float* mat, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        mat[i] = 0.0f;
    }
}

// Print a matrix to stdout — only use for small sizes
inline void print_matrix(const char* name, const float* mat, int rows, int cols) {
    printf("=== %s  (%d x %d) ===\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%9.4f", mat[i * cols + j]);
            if (j < cols - 1) printf(" ");
        }
        printf("\n");
    }
    printf("\n");
}

// ============================================================
// Correctness Verification
// ============================================================

// Returns true if all elements of `test` are within tolerance of `ref`.
// Prints up to 10 mismatches if any are found.
inline bool verify_matrix(const float* ref, const float* test, int M, int N,
                           float rel_tol = 1e-4f, float abs_tol = 1e-4f) {
    int errors = 0;
    for (int i = 0; i < M * N; i++) {
        float diff     = fabsf(ref[i] - test[i]);
        float ref_mag  = fabsf(ref[i]);
        bool  bad      = (diff > abs_tol) && (diff > rel_tol * ref_mag);
        if (bad) {
            if (errors < 10) {
                int row = i / N, col = i % N;
                printf("  [%d,%d] ref=%.6f  test=%.6f  diff=%.2e\n",
                       row, col, ref[i], test[i], diff);
            }
            errors++;
        }
    }
    if (errors > 0) {
        printf("  -> %d / %d mismatches (%.2f%%)\n",
               errors, M * N, 100.0f * errors / (M * N));
    }
    return (errors == 0);
}

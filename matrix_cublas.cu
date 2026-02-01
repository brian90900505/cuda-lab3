#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK_CUDA(call) do {                                \
    cudaError_t err = call;                                  \
    if (err != cudaSuccess) {                                \
        fprintf(stderr, "CUDA error %s:%d: %s\n",             \
                __FILE__, __LINE__, cudaGetErrorString(err));\
        exit(1);                                              \
    }                                                         \
} while(0)

#define CHECK_CUBLAS(call) do {                              \
    cublasStatus_t st = call;                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                       \
        fprintf(stderr, "cuBLAS error %s:%d: status %d\n",    \
                __FILE__, __LINE__, (int)st);                \
        exit(1);                                              \
    }                                                         \
} while(0)

int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    // Host
    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes);
    if (!hA || !hB || !hC) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }

    srand(0);
    for (int i = 0; i < N * N; i++) {
        hA[i] = (float)(rand() % 100) / 100.0f;
        hB[i] = (float)(rand() % 100) / 100.0f;
    }

    // Device
    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc((void**)&dA, bytes));
    CHECK_CUDA(cudaMalloc((void**)&dB, bytes));
    CHECK_CUDA(cudaMalloc((void**)&dC, bytes));

    CHECK_CUDA(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // cuBLAS uses column-major by default.
    // To compute C = A*B in row-major without transposing data,
    // we can compute: C^T = B^T * A^T in column-major.
    // Equivalent call: cublasSgemm(handle, N, N, N, B, A)
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // Timing with CUDA events (kernel time; excludes H2D/D2H copies)
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warm-up (recommended to reduce first-run overhead)
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N,
                             &alpha,
                             dB, N,   // B
                             dA, N,   // A
                             &beta,
                             dC, N)); // C
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N,
                             &alpha,
                             dB, N,
                             dA, N,
                             &beta,
                             dC, N));
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    // Copy back (optional; not included in event timing above)
    CHECK_CUDA(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

    // Output: N,time_in_seconds (to match your GPU txt format)
    printf("%d,%.6f\n", N, ms / 1000.0f);

    // Cleanup
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));
    free(hA); free(hB); free(hC);

    return 0;
}

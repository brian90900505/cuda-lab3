#include <stdio.h>
#include <cuda_runtime.h>
#include <sys/time.h>

// ---------- CPU version ----------
void vec_add_cpu(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}

// ---------- GPU kernel ----------
__global__ void vec_add_gpu(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

// ---------- Timer ----------
double now() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main() {
    const int N = 1 << 24;   // 約 16 million elements
    const size_t bytes = N * sizeof(float);

    // Host memory
    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC_cpu = (float*)malloc(bytes);
    float *hC_gpu = (float*)malloc(bytes);

    for (int i = 0; i < N; i++) {
        hA[i] = 1.0f;
        hB[i] = 2.0f;
    }

    // ---------- CPU ----------
    double t0 = now();
    vec_add_cpu(hA, hB, hC_cpu, N);
    double t1 = now();
    printf("CPU time: %.6f seconds\n", t1 - t0);

    // ---------- GPU ----------
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);

    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    t0 = now();
    vec_add_gpu<<<blocks, threads>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t1 = now();

    cudaMemcpy(hC_gpu, dC, bytes, cudaMemcpyDeviceToHost);

    printf("GPU time: %.6f seconds\n", t1 - t0);

    // ---------- Verify ----------
    bool correct = true;
    for (int i = 0; i < 10; i++) {
        if (hC_cpu[i] != hC_gpu[i]) correct = false;
    }
    printf("Result correct: %s\n", correct ? "YES" : "NO");

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC_cpu); free(hC_gpu);

    return 0;
}

#include <stdio.h>
#include <cuda_runtime.h>

__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global_id
    if (i < N) C[i] = A[i] + B[i];
}

int main() {
    const int N = 16;                 // 先用小尺寸方便看
    const int bytes = N * sizeof(float);

    // Host arrays
    float hA[N], hB[N], hC[N];

    // Initialize
    for (int i = 0; i < N; i++) {
        hA[i] = (float)i;
        hB[i] = (float)(100 + i);
        hC[i] = 0.0f;
    }

    // Device arrays
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);

    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    // Launch config
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    vec_add<<<blocks, threads>>>(dA, dB, dC, N);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);

    // Print result
    for (int i = 0; i < N; i++) {
        printf("C[%d] = %.1f (%.1f + %.1f)\n", i, hC[i], hA[i], hB[i]);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#ifndef TILE
#define TILE 16
#endif

// Tiled CUDA kernel using shared memory
__global__ void matrixMultiplyTiled(const float *A, const float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    // loop over tiles
    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        int Acol = t * TILE + threadIdx.x;
        int Brow = t * TILE + threadIdx.y;

        // load A tile
        if (row < N && Acol < N) As[threadIdx.y][threadIdx.x] = A[row * N + Acol];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        // load B tile
        if (Brow < N && col < N) Bs[threadIdx.y][threadIdx.x] = B[Brow * N + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // compute partial sum
        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = sum;
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 512;

    size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes);

    for (int i = 0; i < N*N; i++) {
        hA[i] = (float)(rand() % 100) / 100.0f;
        hB[i] = (float)(rand() % 100) / 100.0f;
    }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);

    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matrixMultiplyTiled<<<blocks, threads>>>(dA, dB, dC, N);
    cudaEventRecord(stop);

    cudaDeviceSynchronize();

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);

    printf("Tiled CUDA execution time (N=%d, TILE=%d): %.3f ms\n", N, TILE, ms);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC);
    return 0;
}

#include <stdio.h>
#include <cuda_runtime.h>

__global__ void hello_cuda_blocks() {
    printf("Hello from GPU! block=%d thread=%d\n", blockIdx.x, threadIdx.x);
}

int main() {
    // launch 2 blocks, 4 threads each => total 8 threads
    hello_cuda_blocks<<<2, 4>>>();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

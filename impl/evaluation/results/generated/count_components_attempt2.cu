__global__ void componentCount(const int* A, size_t N, int* numComponents) {č
    int idx = threadIdx.x + blockIdx.x * blockDim.x;č
    if (idx < N) {č
        int componentId = A[idx];č
        atomicAdd(numComponents, 1);č
    }č
}
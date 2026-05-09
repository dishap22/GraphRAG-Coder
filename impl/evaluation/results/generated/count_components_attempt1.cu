__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentId = A[idx];
        atomicAdd(numComponents, 1);
    }
}
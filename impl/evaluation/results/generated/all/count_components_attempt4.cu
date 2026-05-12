__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int component = A[idx];
        atomicAdd(&numComponents[component], 1);
    }
}
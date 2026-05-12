__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        if (A[idx] == 1) {
            atomicAdd(numComponents, 1);
        }
    }
}
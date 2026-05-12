__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numThreads = blockDim.x * gridDim.x;

    for (int i = idx; i < N; i += numThreads) {
        for (int j = 0; j < N; j++) {
            if (A[i * N + j] == 1) {
                atomicAdd(numComponents, 1);
            }
        }
    }
}
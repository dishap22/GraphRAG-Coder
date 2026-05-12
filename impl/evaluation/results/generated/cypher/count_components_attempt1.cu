__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int componentId = idx;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                componentId = i;
                break;
            }
        }
        atomicAdd(numComponents, 1);
    }
}
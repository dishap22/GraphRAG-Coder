__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int component = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                component = i + 1;
                break;
            }
        }
        atomicAdd(numComponents, 1);
    }
}
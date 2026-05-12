__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int count = 0;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                count++;
            }
        }
        atomicAdd(numComponents, count);
    }
}
__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        numComponents[idx] = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                atomicAdd(&numComponents[idx], 1);
            }
        }
    }
}
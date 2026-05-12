__global__ void componentCount(const int* A, int* numComponents) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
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
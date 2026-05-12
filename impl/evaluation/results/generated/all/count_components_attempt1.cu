__global__ void componentCount(const int*A, size_t N, int*numComponents) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        int count = 0;
        for (int i = 0; i < N; i++) {
            if (A[tid * N + i] == 1) {
                count++;
            }
        }
        numComponents[tid] = count;
    }
}
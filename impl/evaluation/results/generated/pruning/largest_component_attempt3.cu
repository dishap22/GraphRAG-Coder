__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int count = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                count++;
            }
        }
        if (count > largestComponentSize[0]) {
            largestComponentSize[0] = count;
        }
    }
}
__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentSize = 1;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                componentSize++;
            }
        }
        if (componentSize > *largestComponentSize) {
            *largestComponentSize = componentSize;
        }
    }
}
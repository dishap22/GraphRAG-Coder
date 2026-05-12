__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    int largest = 0;
    for (int i = 0; i < N; i++) {
        if (A[idx * N + i] == 1) {
            int componentSize = 1;
            for (int j = i + 1; j < N; j++) {
                if (A[idx * N + j] == 1) {
                    componentSize++;
                }
            }
            if (componentSize > largest) {
                largest = componentSize;
            }
        }
    }
    atomicMax(largestComponentSize, largest);
}
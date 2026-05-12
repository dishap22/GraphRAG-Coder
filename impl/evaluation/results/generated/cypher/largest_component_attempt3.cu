__global__ void largestComponent(const int* A, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentSize = 1;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                componentSize++;
            }
        }
        if (componentSize > *largestComponentSize) {
            *largestComponentSize = componentSize;
        }
    }
}
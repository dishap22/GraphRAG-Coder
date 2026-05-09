__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentSize = 1;
        int i = idx;
        while (A[i] != i) {
            i = A[i];
            componentSize++;
        }
        atomicMax(largestComponentSize, componentSize);
    }
}
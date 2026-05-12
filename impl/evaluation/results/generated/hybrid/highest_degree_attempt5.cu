__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int max = 0;
    for (int i = 0; i < N; i++) {
        if (A[idx * N + i] > max) {
            max = A[idx * N + i];
        }
    }
    atomicMax(maxDegree, max);
}
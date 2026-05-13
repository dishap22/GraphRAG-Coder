__global__ void maxDegree(const int *A, size_t N, int *maxDegree) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        int count = 0;
        for (size_t col = 0; col < N; ++col) {
            count += A[row * N + col];
        }
        atomicMax(maxDegree, count);
    }
}
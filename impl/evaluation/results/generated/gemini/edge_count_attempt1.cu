__global__ void edgeCount(const int *A, size_t N, int *numEdges) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        int count = 0;
        for (size_t col = 0; col < N; ++col) {
            if (A[row * N + col] != 0) {
                count++;
            }
        }
        if (count > 0) {
            atomicAdd(numEdges, count);
        }
    }
}
__global__ void edgeCount(const int* A, size_t N, int* numEdges) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N * N) {
        int row = idx / N;
        int col = idx % N;
        if (A[row * N + col] == 1) {
            atomicAdd(numEdges, 1);
        }
    }
}
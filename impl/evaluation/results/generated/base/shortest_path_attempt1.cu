__global__ void shortestPathLength(const int* A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int row = idx / N;
        int col = idx % N;
        if (A[row * N + col] == 1) {
            if (row == source && col == dest) {
                atomicAdd(pathLength, 1);
            }
        }
    }
}
__global__ void shortestPathLength(const int*A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (A[idx * N + dest] != -1) {
            pathLength[idx] = A[idx * N + source] + 1;
        } else {
            pathLength[idx] = -1;
        }
    }
}
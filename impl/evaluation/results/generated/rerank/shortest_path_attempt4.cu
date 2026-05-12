__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (A[idx * N + source] != INF && A[idx * N + dest] == INF) {
            A[idx * N + dest] = A[idx * N + source] + 1;
        }
    }
}
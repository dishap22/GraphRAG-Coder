__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int path = A[source * N + idx];
        if (path == 1) {
            pathLength[idx] = A[source * N + dest];
        } else if (path == 0) {
            pathLength[idx] = -1;
        }
    }
}
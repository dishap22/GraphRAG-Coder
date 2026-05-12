__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (A[source * N + idx] == 1 && pathLength[idx] > pathLength[source] + 1) {
        pathLength[idx] = pathLength[source] + 1;
    }
}
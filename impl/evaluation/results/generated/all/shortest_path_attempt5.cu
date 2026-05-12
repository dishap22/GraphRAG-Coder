__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        if (A[idx * N + source] != INF && A[source * N + idx] != INF) {
            pathLength[idx] = A[idx * N + source] + A[source * N + idx];
        } else {
            pathLength[idx] = INF;
        }
    }
}
__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        if (A[idx * N + source] != 0 && A[idx * N + dest] != 0) {
            pathLength[idx] = A[idx * N + source] + A[idx * N + dest];
        } else {
            pathLength[idx] = -1;
        }
    }
}
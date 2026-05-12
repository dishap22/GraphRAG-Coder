__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        if (A[idx * N + idx] == 0) {
            pathLength[idx] = -1;
        } else {
            pathLength[idx] = A[idx * N + idx];
        }
    }
}
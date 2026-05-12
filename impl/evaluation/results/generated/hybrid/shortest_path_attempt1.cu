__global__ void shortestPathLength(const int*A, size_t N, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int pathLength_local = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                pathLength_local++;
            }
        }
        if (idx == dest) {
            pathLength[0] = pathLength_local;
        }
    }
}
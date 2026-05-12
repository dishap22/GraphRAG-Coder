__global__ void shortestPathLength(const int* A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int minPathLength = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                int newPathLength = pathLength[idx] + 1;
                if (newPathLength < minPathLength) {
                    minPathLength = newPathLength;
                }
            }
        }
        if (idx == dest) {
            atomicAdd(pathLength, minPathLength);
        }
    }
}
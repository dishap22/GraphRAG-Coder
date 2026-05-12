__global__ void shortestPathLength(const int* A, size_t N, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int minPathLength = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1 && i != source) {
                int newPathLength = pathLength[idx * N + i] + 1;
                if (newPathLength < minPathLength) {
                    minPathLength = newPathLength;
                }
            }
        }
        pathLength[idx * N + dest] = minPathLength;
    }
}
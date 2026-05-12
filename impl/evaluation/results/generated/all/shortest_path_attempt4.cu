__global__ void shortestPathLength(const int*A, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int min_path = INF;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] != 0) {
                int path = A[idx * N + i] + pathLength[i];
                if (path < min_path) {
                    min_path = path;
                }
            }
        }
        if (min_path < INF) {
            pathLength[idx] = min_path;
        }
    }
}
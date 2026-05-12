__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int min_path = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1 && i != source && i != dest) {
                int path = pathLength[idx * N + i];
                if (path < min_path) {
                    min_path = path;
                }
            }
        }
        if (min_path != INT_MAX) {
            pathLength[idx * N + dest] = min_path + 1;
        }
    }
}
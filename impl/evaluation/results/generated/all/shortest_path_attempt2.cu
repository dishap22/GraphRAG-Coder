__global__ void shortestPathLength(const int*A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int min_path_length = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                int path_length = shortestPathLength(A, N, i, dest, pathLength);
                if (path_length < min_path_length) {
                    min_path_length = path_length;
                }
            }
        }
        if (idx == source) {
            pathLength[idx] = min_path_length;
        }
    }
}
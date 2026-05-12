__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int min_dist = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] != 0) {
                int dist = A[idx * N + i];
                if (dist < min_dist) {
                    min_dist = dist;
                }
            }
        }
        pathLength[idx] = min_dist;
    }
}
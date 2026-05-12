__global__ void shortestPathLength(const int*A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int dist[N];
        for (int i = 0; i < N; i++) {
            dist[i] = INT_MAX;
        }
        dist[source] = 0;

        for (int i = 0; i < N - 1; i++) {
            for (int u = 0; u < N; u++) {
                for (int v = 0; v < N; v++) {
                    if (A[u * N + v] == 1 && dist[u] != INT_MAX && dist[v] > dist[u] + 1) {
                        dist[v] = dist[u] + 1;
                    }
                }
            }
        }

        if (dist[dest] != INT_MAX) {
            pathLength[idx] = dist[dest];
        } else {
            pathLength[idx] = -1;
        }
    }
}
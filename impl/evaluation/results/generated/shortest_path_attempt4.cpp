int shortestPathLength(std::vector<int> const&A, size_t N, int source, int dest) {
    std::vector<std::vector<int>> adjacencyMatrix(N, std::vector<int>(N, 0));
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            adjacencyMatrix[i][j] = A[i * N + j];
        }
    }

    std::vector<int> dist(N, std::numeric_limits<int>::max());
    dist[source] = 0;

    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (adjacencyMatrix[u][v] == 1 && dist[u] != std::numeric_limits<int>::max() && dist[u] + 1 < dist[v]) {
                    dist[v] = dist[u] + 1;
                }
            }
        }
    }

    return dist[dest];
}
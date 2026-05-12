int shortestPathLength(std::vector<int> const&A, size_t N, int source, int dest) {
    std::vector<int> dist(N, std::numeric_limits<int>::max());
    dist[source] = 0;

    std::queue<int> q;
    q.push(source);

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (size_t v = 0; v < N; v++) {
            if (A[u * N + v] == 1 && dist[v] == std::numeric_limits<int>::max()) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }

    return dist[dest];
}
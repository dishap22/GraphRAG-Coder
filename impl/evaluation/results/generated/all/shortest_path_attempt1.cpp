int shortestPathLength(std::vector<int> const& A, size_t N, int source, int dest) {
    std::vector<int> dist(N, std::numeric_limits<int>::max());
    std::vector<int> parent(N, -1);

    dist[source] = 0;

    std::queue<int> q;
    q.push(source);

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (int v = 0; v < N; v++) {
            if (A[u * N + v] == 1 && dist[v] > dist[u] + 1) {
                dist[v] = dist[u] + 1;
                parent[v] = u;
                q.push(v);
            }
        }
    }

    return dist[dest];
}
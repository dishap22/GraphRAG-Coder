int shortestPathLength(vector<int> const&A, size_t N, int source, int dest) {
    vector<vector<int>> adj(N);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (A[i * N + j] == 1) {
                adj[i].push_back(j);
            }
        }
    }

    vector<int> dist(N, numeric_limits<int>::max());
    dist[source] = 0;

    queue<int> q;
    q.push(source);

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (int v : adj[u]) {
            if (dist[v] > dist[u] + 1) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }

    return dist[dest];
}
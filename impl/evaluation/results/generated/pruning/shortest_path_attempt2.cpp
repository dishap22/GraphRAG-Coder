int shortestPathLength(vector<int> const& A, size_t N, int source, int dest) {
    // Create an adjacency matrix from the given adjacency matrix A
    vector<vector<int>> adj(N, vector<int>(N, 0));
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            adj[i][j] = A[i * N + j];
        }
    }

    // Create a distance vector to store the shortest path length from source to each vertex
    vector<int> dist(N, numeric_limits<int>::max());
    dist[source] = 0;

    // Create a queue to store the vertices to be processed
    queue<int> q;
    q.push(source);

    // Perform BFS to find the shortest path length from source to each vertex
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        int u = q.front();
        q.pop();

        for (size_t v = 0; v < N; ++v) {
            if (adj[u][v] && dist[v] > dist[u] + 1) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }

    // Return the shortest path length from source to dest
    return dist[dest];
}
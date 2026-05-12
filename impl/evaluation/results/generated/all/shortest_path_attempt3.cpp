int shortestPathLength(vector<int> const& A, size_t N, int source, int dest) {
    // Initialize the distance array to infinity for all vertices.
    vector<int> dist(N, numeric_limits<int>::max());
    dist[source] = 0;

    // Initialize the queue with the source vertex.
    queue<int> q;
    q.push(source);

    // Perform BFS from the source vertex.
    while (!q.empty()) {
        int u = q.front();
        q.pop();

        // Check all the neighbors of the current vertex.
        for (int v = 0; v < N; v++) {
            if (A[u * N + v] == 1 && dist[u] + 1 < dist[v]) {
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
    }

    // Return the distance to the destination vertex.
    return dist[dest];
}
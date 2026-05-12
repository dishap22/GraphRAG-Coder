vector<int> componentCount(vector<int> const& A, size_t N) {
    vector<int> component_count(N, 0);
    vector<int> edgeMap(N * N, -1);
    vector<int> vertexMap(N, -1);
    vector<int> dist(N, 0);
    vector<int> parent(N, -1);

    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            if (A[i * N + j] == 1) {
                edgeMap[i * N + j] = j;
            }
        }
    }
#pragma omp parallel
    {
#pragma omp for
        for (size_t i = 0; i < N; i++) {
            if (vertexMap[i] == -1) {
                queue<int> q;
                q.push(i);
                vertexMap[i] = component_count[component_count.size() - 1];
                dist[i] = 0;

                while (!q.empty()) {
                    int u = q.front();
                    q.pop();

                    for (size_t v = 0; v < N; v++) {
                        if (edgeMap[u * N + v] != -1 && vertexMap[edgeMap[u * N + v]] == -1) {
                            q.push(edgeMap[u * N + v]);
                            vertexMap[edgeMap[u * N + v]] = component_count[component_count.size() - 1];
                            dist[edgeMap[u * N + v]] = dist[u] + 1;
                        }
                    }
                }

                component_count[component_count.size() - 1]++;
            }
        }
    }

    return component_count;
}
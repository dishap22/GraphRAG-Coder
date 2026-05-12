int largestComponent(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, -1);
    vector<int> vertexMap(N, -1);
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (edgeMap[i] == -1) {
            edgeMap[i] = i;
            vertexMap[i] = i;
        }
    }

    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (A[i * N + j] == 1) {
                int u = edgeMap[i];
                int v = edgeMap[j];
                if (u == v) continue;
                if (vertexMap[u] != vertexMap[v]) {
                    int new_u = u;
                    int new_v = v;
                    if (vertexMap[u] < vertexMap[v]) {
                        swap(new_u, new_v);
                    }
                    for (size_t k = 0; k < N; ++k) {
                        if (vertexMap[k] == vertexMap[u]) {
                            vertexMap[k] = vertexMap[v];
                        }
                    }
                }
            }
        }
    }

    int max_size = 0;
    for (size_t i = 0; i < N; ++i) {
        max_size = max(max_size, vertexMap[i] + 1);
    }

    return max_size;
}
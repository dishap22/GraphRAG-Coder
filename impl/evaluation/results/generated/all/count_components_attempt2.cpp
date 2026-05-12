int componentCount(vector<int> const& A, size_t N) {
    Graph G;
    G.V = N;
    G.E = N * (N - 1) / 2;
    G.adj.resize(N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (A[i * N + j] == 1) {
                G.adj[i].push_back(j);
                G.adj[j].push_back(i);
            }
        }
    }

    vector<int> U(N, -1);
    vector<int> F(N, -1);

    int C = 0;
    for (size_t i = 0; i < N; ++i) {
        if (U[i] == -1) {
            edgeMap(G, U, F, C++);
        }
    }

    return C;
}
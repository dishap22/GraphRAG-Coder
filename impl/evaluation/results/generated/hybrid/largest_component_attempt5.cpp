int largestComponent(std::vector<int> const& A, size_t N) {
    std::vector<int> parent(N);
    std::vector<int> rank(N);
    std::vector<int> size(N);

    for (size_t i = 0; i < N; ++i) {
        parent[i] = i;
        rank[i] = 0;
        size[i] = 1;
    }

    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (A[i] == A[j]) {
                edges.push_back(Edge(i, j));
            }
        }
    }

    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        return a.u < b.u;
    });

    int componentCount = 0;
    for (const auto& edge : edges) {
        int u = edge.u;
        int v = edge.v;

        int pu = find(u);
        int pv = find(v);

        if (pu != pv) {
            if (rank[pu] < rank[pv]) {
                parent[pu] = pv;
                size[pv] += size[pu];
            } else {
                parent[pv] = pu;
                size[pu] += size[pv];
                if (rank[pu] == rank[pv]) {
                    ++rank[pu];
                }
            }

            ++componentCount;
        }
    }

    return componentCount;
}
int largestComponent(std::vector<int> const&A, size_t N) {
    std::vector<int> parent(N);
    std::vector<int> rank(N);

    for (size_t i = 0; i < N; ++i) {
        parent[i] = i;
        rank[i] = 0;
    }

    int max_size = 0;

    #pragma omp parallel for reduction(max:max_size)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (A[i * N + j] == 1) {
                int x = find(parent, i);
                int y = find(parent, j);

                if (x != y) {
                    if (rank[x] > rank[y]) {
                        parent[y] = x;
                    } else {
                        parent[x] = y;

                        if (rank[x] == rank[y]) {
                            ++rank[y];
                        }
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < N; ++i) {
        if (parent[i] == i) {
            max_size++;
        }
    }

    return max_size;
}
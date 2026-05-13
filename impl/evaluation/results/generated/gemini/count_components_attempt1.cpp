int componentCount(std::vector<int> const& A, size_t N) {
    if (N == 0) return 0;

    std::vector<size_t> parent(N);
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        parent[i] = i;
    }
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (A[i * N + j]) {
                size_t root_i = i;
                while (parent[root_i] != root_i) {
                    root_i = parent[root_i];
                }
                size_t root_j = j;
                while (parent[root_j] != root_j) {
                    root_j = parent[root_j];
                }

                if (root_i != root_j) {
#pragma omp critical
                    {
                        size_t r_i = i;
                        while (parent[r_i] != r_i) {
                            r_i = parent[r_i];
                        }
                        size_t r_j = j;
                        while (parent[r_j] != r_j) {
                            r_j = parent[r_j];
                        }
                        if (r_i != r_j) {
                            parent[r_i] = r_j;
                        }
                    }
                }
            }
        }
    }

    int count = 0;
#pragma omp parallel for reduction(+:count)
    for (size_t i = 0; i < N; ++i) {
        if (parent[i] == i) {
            count++;
        }
    }

    return count;
}
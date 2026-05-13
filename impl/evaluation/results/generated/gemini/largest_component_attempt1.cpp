int largestComponent(std::vector<int> const& A, size_t N) {
    if (N == 0) return 0;
    if (N == 1) return 1;

    std::vector<size_t> global_parent(N);
    for (size_t i = 0; i < N; ++i) {
        global_parent[i] = i;
    }
#pragma omp parallel
    {
        std::vector<size_t> local_parent(N);
        for (size_t i = 0; i < N; ++i) {
            local_parent[i] = i;
        }
        std::vector<std::pair<size_t, size_t>> local_unions;
#pragma omp for schedule(dynamic)
        for (int i = 0; i < (int)N; ++i) {
            for (int j = i + 1; j < (int)N; ++j) {
                if (A[(size_t)i * N + (size_t)j]) {
                    size_t root_i = (size_t)i;
                    while (local_parent[root_i] != root_i) {
                        local_parent[root_i] = local_parent[local_parent[root_i]];
                        root_i = local_parent[root_i];
                    }
                    size_t root_j = (size_t)j;
                    while (local_parent[root_j] != root_j) {
                        local_parent[root_j] = local_parent[local_parent[root_j]];
                        root_j = local_parent[root_j];
                    }
                    if (root_i != root_j) {
                        local_parent[root_i] = root_j;
                        local_unions.push_back({root_i, root_j});
                    }
                }
            }
        }
#pragma omp critical
        {
            for (auto const& edge : local_unions) {
                size_t root_i = edge.first;
                while (global_parent[root_i] != root_i) {
                    global_parent[root_i] = global_parent[global_parent[root_i]];
                    root_i = global_parent[root_i];
                }
                size_t root_j = edge.second;
                while (global_parent[root_j] != root_j) {
                    global_parent[root_j] = global_parent[global_parent[root_j]];
                    root_j = global_parent[root_j];
                }
                if (root_i != root_j) {
                    global_parent[root_i] = root_j;
                }
            }
        }
    }

    std::vector<int> sizes(N, 0);
    int max_size = 0;
    for (size_t i = 0; i < N; ++i) {
        size_t root = i;
        while (global_parent[root] != root) {
            root = global_parent[root];
        }
        sizes[root]++;
        if (sizes[root] > max_size) {
            max_size = sizes[root];
        }
    }

    return max_size;
}
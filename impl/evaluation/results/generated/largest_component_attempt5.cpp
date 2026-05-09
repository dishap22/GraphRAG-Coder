int largestComponent(std::vector<int> const&A, size_t N) {
    std::vector<int> visited(N, 0);
    int max_size = 0;

    #pragma omp parallel for reduction(max : max_size)
    for (size_t i = 0; i < N; ++i) {
        if (!visited[i]) {
            int size = 0;
            std::vector<int> stack;
            stack.push_back(i);
            visited[i] = 1;

            while (!stack.empty()) {
                int node = stack.back();
                stack.pop_back();
                size++;

                for (size_t j = 0; j < N; ++j) {
                    if (A[node * N + j] && !visited[j]) {
                        stack.push_back(j);
                        visited[j] = 1;
                    }
                }
            }

            max_size = std::max(max_size, size);
        }
    }

    return max_size;
}
int componentCount(std::vector<int> const&A, size_t N) {
    std::vector<int> visited(N, 0);
    int count = 0;

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (visited[i] == 0) {
            #pragma omp critical
            {
                if (visited[i] == 0) {
                    count++;
                    dfs(A, visited, i);
                }
            }
        }
    }

    return count;
}
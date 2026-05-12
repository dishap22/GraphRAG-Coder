int componentCount(std::vector<int> const& A, size_t N) {
    std::vector<bool> visited(N, false);
    int count = 0;
#pragma omp parallel for reduction(+:count)
    for (size_t i = 0; i < N; ++i) {
        if (!visited[i]) {
            std::queue<size_t> q;
            q.push(i);
            visited[i] = true;
            while (!q.empty()) {
                size_t u = q.front();
                q.pop();
                for (size_t v = 0; v < N; ++v) {
                    if (A[u * N + v] && !visited[v]) {
                        q.push(v);
                        visited[v] = true;
                    }
                }
            }
            ++count;
        }
    }

    return count;
}
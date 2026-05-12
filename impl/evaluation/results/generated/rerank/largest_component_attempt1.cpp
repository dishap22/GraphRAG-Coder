int largestComponent(vector<int> const&A, size_t N) {
    int result = 0;
    vector<int> visited(N, 0);
    vector<int> componentSize(N, 0);
#pragma omp parallel for reduction(max:result)
    for (size_t i = 0; i < N; ++i) {
        if (!visited[i]) {
            int componentSize = 0;
            queue<int> q;
            q.push(i);
            visited[i] = 1;
            while (!q.empty()) {
                int u = q.front();
                q.pop();
                componentSize++;
                for (size_t v = 0; v < N; ++v) {
                    if (A[u * N + v] && !visited[v]) {
                        q.push(v);
                        visited[v] = 1;
                    }
                }
            }
#pragma omp atomic
            result = max(result, componentSize);
        }
    }

    return result;
}
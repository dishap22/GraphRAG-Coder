int componentCount(vector<int> const&A, size_t N) {
    vector<bool> visited(N, false);
    int componentCount = 0;
#pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        if (!visited[i]) {
#pragma omp critical
            {
                componentCount++;
            }

            queue<size_t> q;
            q.push(i);
            visited[i] = true;

            while (!q.empty()) {
                size_t u = q.front();
                q.pop();

                for (size_t v = 0; v < N; v++) {
                    if (!visited[v] && A[u * N + v] == 1) {
                        q.push(v);
                        visited[v] = true;
                    }
                }
            }
        }
    }

    return componentCount;
}
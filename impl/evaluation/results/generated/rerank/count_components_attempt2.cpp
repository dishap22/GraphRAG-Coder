int componentCount(vector<int> const& A, size_t N) {
    vector<int> visited(N, 0);
    int count = 0;
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (!visited[i]) {
            queue<size_t> q;
            q.push(i);
            while (!q.empty()) {
                size_t curr = q.front();
                q.pop();
                if (!visited[curr]) {
                    visited[curr] = 1;
                    for (size_t j = 0; j < N; ++j) {
                        if (A[curr * N + j] == 1) {
                            q.push(j);
                        }
                    }
                }
            }
            ++count;
        }
    }

    return count;
}
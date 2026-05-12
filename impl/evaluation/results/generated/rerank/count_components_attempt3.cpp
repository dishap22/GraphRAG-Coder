int componentCount(vector<int> const&A, size_t N) {
    vector<int> visited(N, 0);
    int count = 0;
#pragma omp parallel for
    for (size_t i = 0; i < N; i++) {
        if (visited[i] == 0) {
#pragma omp critical
            {
                count++;
            }
            queue<int> q;
            q.push(i);
            visited[i] = 1;

            while (!q.empty()) {
                int u = q.front();
                q.pop();
                for (size_t j = 0; j < N; j++) {
                    if (A[u * N + j] == 1 && visited[j] == 0) {
                        q.push(j);
                        visited[j] = 1;
                    }
                }
            }
        }
    }

    return count;
}
int componentCount(vector<int> const& A, size_t N) {
    vector<int> visited(N, 0);
    int count = 0;
#pragma omp parallel for
    for (int i = 0; i < N; i++) {
        if (visited[i] == 0) {
#pragma omp critical
            {
                if (visited[i] == 0) {
                    count++;
                    queue<int> q;
                    q.push(i);
                    visited[i] = 1;

                    while (!q.empty()) {
                        int u = q.front();
                        q.pop();

                        for (int v = 0; v < N; v++) {
                            if (A[u * N + v] == 1 && visited[v] == 0) {
                                q.push(v);
                                visited[v] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    return count;
}
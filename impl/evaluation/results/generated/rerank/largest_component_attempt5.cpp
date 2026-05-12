int largestComponent(std::vector<int>const&A, size_t N) {
    std::vector<int> visited(N, 0);
    std::vector<int> componentSize(N, 0);
    int maxComponentSize = 0;
#pragma omp parallel for reduction(max:maxComponentSize)
    for (int i = 0; i < N; i++) {
        if (visited[i] == 0) {
            std::queue<int> q;
            q.push(i);
            visited[i] = 1;
            int componentSize = 1;

            while (!q.empty()) {
                int v = q.front();
                q.pop();

                for (int j = 0; j < N; j++) {
                    if (A[v * N + j] == 1 && visited[j] == 0) {
                        q.push(j);
                        visited[j] = 1;
                        componentSize++;
                    }
                }
            }
#pragma omp critical
            maxComponentSize = std::max(maxComponentSize, componentSize);
        }
    }

    return maxComponentSize;
}
int largestComponent(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, -1);
    vector<int> vertexMap(N, -1);
    int numComponents = 0;
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (vertexMap[i] == -1) {
            queue<int> q;
            q.push(i);
            vertexMap[i] = numComponents;

            while (!q.empty()) {
                int u = q.front();
                q.pop();

                for (size_t j = 0; j < N; ++j) {
                    if (A[u * N + j] && vertexMap[j] == -1) {
                        q.push(j);
                        vertexMap[j] = numComponents;
                    }
                }
            }

            ++numComponents;
        }
    }

    return numComponents;
}
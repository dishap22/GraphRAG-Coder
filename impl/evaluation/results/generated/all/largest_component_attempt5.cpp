int largestComponent(vector<int> const&A, size_t N) {
    vector<int> vertexMap(N, -1);
    vector<int> edgeMap(N * N, -1);
    vector<int> component(N, -1);
    vector<int> radii(N, 0);
    vector<int> distances(N, numeric_limits<int>::max());
    vector<int> parent(N, -1);
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (vertexMap[i] != -1) continue;
        queue<int> q;
        q.push(i);
        distances[i] = 0;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (size_t j = 0; j < N; ++j) {
                if (A[u * N + j] == 0) continue;
                if (vertexMap[j] == -1) {
                    vertexMap[j] = i;
                    edgeMap[u * N + j] = i;
                    q.push(j);
                } else if (vertexMap[j] != i) {
                    edgeMap[u * N + j] = i;
                }
            }
        }
    }
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (component[i] != -1) continue;
        queue<int> q;
        q.push(i);
        component[i] = i;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (size_t j = 0; j < N; ++j) {
                if (A[u * N + j] == 0) continue;
                if (component[j] == -1) {
                    component[j] = i;
                    q.push(j);
                }
            }
        }
    }
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (component[i] != i) continue;
        int u = i;
        while (u != -1) {
            radii[u]++;
            u = component[vertexMap[u]];
        }
    }

    int maxRadius = 0;
    for (size_t i = 0; i < N; ++i) {
        maxRadius = max(maxRadius, radii[i]);
    }

    return maxRadius;
}
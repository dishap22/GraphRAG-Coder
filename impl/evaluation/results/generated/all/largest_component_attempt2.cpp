int largestComponent(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, 0);
    vector<int> vertexMap(N, 0);
    vector<int> componentMap(N, 0);
    vector<int> componentSize(N, 0);
    vector<int> componentRadius(N, 0);
    vector<int> componentBetweenness(N, 0);
    vector<int> componentCentrality(N, 0);
    vector<int> componentBFS(N, 0);

    // Initialize componentMap and componentSize
    for (size_t i = 0; i < N; ++i) {
        componentMap[i] = i;
        componentSize[i] = 1;
    }

    // Initialize componentRadius and componentBetweenness
    for (size_t i = 0; i < N; ++i) {
        componentRadius[i] = 0;
        componentBetweenness[i] = 0;
    }

    // Initialize componentCentrality
    for (size_t i = 0; i < N; ++i) {
        componentCentrality[i] = 0;
    }

    // Initialize componentBFS
    for (size_t i = 0; i < N; ++i) {
        componentBFS[i] = 0;
    }

    // Perform BFS on each component
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (componentMap[i] == i) {
            queue<int> q;
            q.push(i);
            componentBFS[i] = 1;
            while (!q.empty()) {
                int u = q.front();
                q.pop();
                for (size_t j = 0; j < N; ++j) {
                    if (A[u * N + j] == 1 && componentMap[j] == i) {
                        componentBFS[i]++;
                        q.push(j);
                    }
                }
            }
        }
    }

    // Compute componentRadius and componentBetweenness
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (componentMap[i] == i) {
            componentRadius[i] = componentBFS[i];
            componentBetweenness[i] = componentBFS[i] * componentSize[i];
        }
    }

    // Compute componentCentrality
#pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (componentMap[i] == i) {
            componentCentrality[i] = componentBetweenness[i] / componentRadius[i];
        }
    }

    // Find the largest component
    int maxComponentSize = 0;
    for (size_t i = 0; i < N; ++i) {
        if (componentSize[i] > maxComponentSize) {
            maxComponentSize = componentSize[i];
        }
    }

    return maxComponentSize;
}
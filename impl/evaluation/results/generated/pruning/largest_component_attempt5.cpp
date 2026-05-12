int largestComponent(vector<int> const& A, size_t N) {
    vector<int> edgeMap(N, -1);
    vector<int> vertexMap(N, -1);
    vector<int> componentMap(N, -1);
    vector<int> componentSizes(N, 0);
    int numComponents = 0;
#pragma omp parallel
    {
#pragma omp for
        for (int i = 0; i < N; i++) {
            if (vertexMap[i] == -1) {
                queue<int> q;
                q.push(i);
                vertexMap[i] = numComponents;
                componentMap[numComponents] = i;
                componentSizes[numComponents] = 1;

                while (!q.empty()) {
                    int curr = q.front();
                    q.pop();

                    for (int j = 0; j < N; j++) {
                        if (A[curr * N + j] == 1 && vertexMap[j] == -1) {
                            q.push(j);
                            vertexMap[j] = numComponents;
                            componentMap[numComponents] = i;
                            componentSizes[numComponents]++;
                        }
                    }
                }

                numComponents++;
            }
        }
    }

    int maxSize = 0;
    for (int i = 0; i < numComponents; i++) {
        maxSize = max(maxSize, componentSizes[i]);
    }

    return maxSize;
}
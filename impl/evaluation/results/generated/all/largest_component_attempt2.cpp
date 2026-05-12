int largestComponent(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, -1);
    vector<int> vertexMap(N, -1);
    int numComponents = 0;
#pragma omp parallel
    {
#pragma omp single
        {
            for (int i = 0; i < N; ++i) {
                if (vertexMap[i] == -1) {
                    numComponents++;
                    queue<int> q;
                    q.push(i);
                    vertexMap[i] = numComponents;

                    while (!q.empty()) {
                        int curr = q.front();
                        q.pop();

                        for (int j = 0; j < N; ++j) {
                            if (A[curr * N + j] == 1 && vertexMap[j] == -1) {
                                q.push(j);
                                vertexMap[j] = numComponents;
                            }
                        }
                    }
                }
            }
        }
    }

    return numComponents;
}
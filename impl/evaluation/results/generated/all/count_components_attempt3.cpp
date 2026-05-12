vector<int> componentCount(vector<int> const& A, size_t N) {
    vector<int> componentMap(N, -1);
    int componentCount = 0;
#pragma omp parallel
    {
#pragma omp for
        for (int i = 0; i < N; i++) {
            if (componentMap[i] == -1) {
                componentCount++;
                queue<int> q;
                q.push(i);
                componentMap[i] = componentCount;

                while (!q.empty()) {
                    int curr = q.front();
                    q.pop();

                    for (int j = 0; j < N; j++) {
                        if (A[curr * N + j] == 1 && componentMap[j] == -1) {
                            q.push(j);
                            componentMap[j] = componentCount;
                        }
                    }
                }
            }
        }
    }

    return componentMap;
}
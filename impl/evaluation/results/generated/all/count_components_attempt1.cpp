int componentCount(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, 0);
    vector<int> vertexMap(N, 0);
    int count = 0;
#pragma omp parallel
    {
#pragma omp for
        for (int i = 0; i < N; i++) {
            if (A[i] == 1) {
                edgeMap[i] = 1;
            }
        }
#pragma omp for
        for (int i = 0; i < N; i++) {
            if (edgeMap[i] == 1) {
                vertexMap[i] = 1;
            }
        }
    }

    for (int i = 0; i < N; i++) {
        if (vertexMap[i] == 1) {
            count++;
        }
    }

    return count;
}
int edgeCount(vector<int> const&A, size_t N) {
    int count = 0;
#pragma omp parallel for reduction(+:count)
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (A[i * N + j] == 1) {
                count++;
            }
        }
    }
    return count;
}
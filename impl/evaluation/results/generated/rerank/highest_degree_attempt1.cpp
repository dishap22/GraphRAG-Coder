int maxDegree(vector<int> const& A, size_t N) {
    int maxDegree = numeric_limits<int>::min();
#pragma omp parallel for reduction(max:maxDegree)
    for (size_t i = 0; i < N; ++i) {
        int degree = 0;
        for (size_t j = 0; j < N; ++j) {
            if (A[i * N + j] == 1) {
                ++degree;
            }
        }
        maxDegree = max(maxDegree, degree);
    }
    return maxDegree;
}
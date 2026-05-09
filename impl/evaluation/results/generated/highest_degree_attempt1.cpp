int maxDegree(const std::vector<int>& A, size_t N) {
    int max_degree = 0;
    #pragma omp parallel for reduction(max:max_degree)
    for (size_t i = 0; i < N; ++i) {
        int local_max_degree = 0;
        for (size_t j = 0; j < N; ++j) {
            if (A[i][j] == 1) {
                ++local_max_degree;
            }
        }
        max_degree = std::max(max_degree, local_max_degree);
    }
    return max_degree;
}
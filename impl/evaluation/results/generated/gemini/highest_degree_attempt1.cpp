int maxDegree(std::vector<int> const& A, size_t N) {
    int max_deg = 0;
#pragma omp parallel for reduction(max: max_deg)
    for (size_t i = 0; i < N; ++i) {
        int current_deg = 0;
        for (size_t j = 0; j < N; ++j) {
            current_deg += A[i * N + j];
        }
        if (current_deg > max_deg) {
            max_deg = current_deg;
        }
    }
    return max_deg;
}
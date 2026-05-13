int edgeCount(std::vector<int> const& A, size_t N) {
    int count = 0;
    size_t totalElements = N * N;
#pragma omp parallel for reduction(+:count)
    for (size_t i = 0; i < totalElements; ++i) {
        if (A[i] != 0) {
            count++;
        }
    }
    return count;
}
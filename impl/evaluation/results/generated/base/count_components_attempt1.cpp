int componentCount(std::vector<int> const& A, size_t N) {
    std::vector<int> visited(N, 0);
    int count = 0;

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (visited[i] == 0) {
            #pragma omp parallel for
            for (size_t j = 0; j < N; ++j) {
                if (A[i][j] == 1 && visited[j] == 0) {
                    visited[j] = 1;
                    #pragma omp parallel for
                    for (size_t k = 0; k < N; ++k) {
                        if (A[j][k] == 1 && visited[k] == 0) {
                            visited[k] = 1;
                            #pragma omp parallel for
                            for (size_t l = 0; l < N; ++l) {
                                if (A[k][l] == 1 && visited[l] == 0) {
                                    visited[l] = 1;
                                }
                            }
                        }
                    }
                }
            }
            ++count;
        }
    }

    return count;
}
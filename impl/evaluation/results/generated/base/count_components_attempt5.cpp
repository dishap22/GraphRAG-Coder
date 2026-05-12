int componentCount(std::vector<int> const& A, size_t N) {
    std::vector<int> visited(N, 0);
    int count = 0;

    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        if (visited[i] == 0) {
            #pragma omp task
            {
                visited[i] = 1;
                for (size_t j = i + 1; j < N; ++j) {
                    if (A[i * N + j] == 1) {
                        #pragma omp task
                        {
                            visited[j] = 1;
                        }
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < N; ++i) {
        if (visited[i] == 0) {
            count++;
        }
    }

    return count;
}
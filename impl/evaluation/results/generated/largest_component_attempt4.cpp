int largestComponent(std::vector<int> const& A, size_t N) {
    std::vector<int> component(N, -1);
    int largest = 0;

    #pragma omp parallel for reduction(max : largest)
    for (size_t i = 0; i < N; ++i) {
        if (component[i] == -1) {
            int size = 0;
            std::vector<int> stack;
            stack.push_back(i);

            while (!stack.empty()) {
                int current = stack.back();
                stack.pop_back();

                if (component[current] == -1) {
                    component[current] = size;
                    ++size;
                }

                for (size_t j = 0; j < N; ++j) {
                    if (A[current * N + j] == 1 && component[j] == -1) {
                        stack.push_back(j);
                    }
                }
            }

            largest = std::max(largest, size);
        }
    }

    return largest;
}
int largestComponent(vector<int> const&A, size_t N) {
    int result = 0;
#pragma omp parallel
    {
        int local_result = 0;
#pragma omp for reduction(max:local_result)
        for (size_t i = 0; i < N; ++i) {
            if (A[i] == 1) {
                local_result++;
            }
        }
#pragma omp critical
        {
            result = max(result, local_result);
        }
    }
    return result;
}
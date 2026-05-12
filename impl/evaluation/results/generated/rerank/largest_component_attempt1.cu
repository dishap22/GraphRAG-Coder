__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int local_max = 0;
    int local_count = 0;

    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        if (A[i] == 1) {
            local_count++;
            if (local_count > local_max) {
                local_max = local_count;
            }
        } else {
            local_count = 0;
        }
    }

    if (local_max > *largestComponentSize) {
        *largestComponentSize = local_max;
    }
}
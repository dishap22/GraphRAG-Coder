__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int local_max = 0;
    int local_size = 0;

    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        if (A[i] == 1) {
            local_max = MAX(local_max, i);
            local_size++;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        largestComponentSize[blockIdx.x] = local_max;
        largestComponentSize[blockIdx.x + gridDim.x] = local_size;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        int max_idx = 0;
        int max_size = 0;

        for (int i = 0; i < gridDim.x; i++) {
            if (largestComponentSize[i] > max_size) {
                max_idx = i;
                max_size = largestComponentSize[i];
            }
        }

        largestComponentSize[0] = max_idx;
        largestComponentSize[1] = max_size;
    }
}
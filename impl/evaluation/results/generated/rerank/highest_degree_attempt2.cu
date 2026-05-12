__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    __shared__ int shared_max;
    if (threadIdx.x == 0) shared_max = -1;
    __syncthreads();

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int degree = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) degree++;
        }
        if (degree > shared_max) shared_max = degree;
    }
    __syncthreads();

    if (threadIdx.x == 0) maxDegree[blockIdx.x] = shared_max;
}
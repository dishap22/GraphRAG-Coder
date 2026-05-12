__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int max = 0;

    if (idx < N) {
        int degree = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                degree++;
            }
        }
        max = (degree > max) ? degree : max;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        *maxDegree = max;
    }
}
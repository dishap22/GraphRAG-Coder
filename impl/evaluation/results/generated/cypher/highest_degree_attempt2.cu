__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int degree = 0;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                degree++;
            }
        }
        if (degree > *maxDegree) {
            *maxDegree = degree;
        }
    }
}
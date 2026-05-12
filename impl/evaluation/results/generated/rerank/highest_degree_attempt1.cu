__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int degree = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                degree++;
            }
        }
        if (degree > maxDegree[0]) {
            maxDegree[0] = degree;
        }
    }
}
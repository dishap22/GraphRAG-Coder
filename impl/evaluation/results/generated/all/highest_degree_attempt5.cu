__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int sum = 0;
    if (idx < N) {
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                sum++;
            }
        }
    }
    if (sum > maxDegree[0]) {
        maxDegree[0] = sum;
    }
}
__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int sum = 0;
    for (int i = 0; i < N; i++) {
        if (A[idx * N + i] == 1) {
            sum++;
        }
    }
    maxDegree[idx] = sum;
}
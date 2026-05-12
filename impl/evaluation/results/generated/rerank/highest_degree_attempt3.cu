__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int maxDeg = 0;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                maxDeg++;
            }
        }
        if (maxDeg > maxDegree[0]) {
            maxDegree[0] = maxDeg;
        }
    }
}
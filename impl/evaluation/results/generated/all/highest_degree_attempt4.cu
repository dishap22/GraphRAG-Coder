__global__ void maxDegree(const int* A, int* maxDegree) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int degree = 0;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                degree++;
            }
        }
        atomicMax(maxDegree, degree);
    }
}
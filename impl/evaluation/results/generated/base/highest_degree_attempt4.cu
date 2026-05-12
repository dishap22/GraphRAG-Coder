__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {č
    int idx = threadIdx.x + blockIdx.x * blockDim.x;č
    int max = 0;č
č
    if (idx < N) {č
        for (int i = 0; i < N; i++) {č
            if (A[idx * N + i] == 1) {č
                max++;č
            }č
        }č
    }č
č
    if (max > *maxDegree) {č
        *maxDegree = max;č
    }č
}
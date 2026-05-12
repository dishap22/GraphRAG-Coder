__global__ void edgeCount(const int* A, size_t N, int* numEdges) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int count = 0;
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                count++;
            }
        }
        atomicAdd(numEdges, count);
    }
}
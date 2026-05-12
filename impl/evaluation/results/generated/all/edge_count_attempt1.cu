__global__ void edgeCount(const int* A, size_t N, int* numEdges) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        for (int j = 0; j < N; j++) {
            if (A[idx * N + j] == 1) {
                atomicAdd(numEdges, 1);
            }
        }
    }
}
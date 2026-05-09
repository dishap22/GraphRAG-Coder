__global__ void edgeCount(const int* A, size_t N, int* numEdges) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                atomicAdd(numEdges, 1);
            }
        }
    }
}
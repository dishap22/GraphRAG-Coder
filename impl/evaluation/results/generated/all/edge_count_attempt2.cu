__global__ void edgeCount(const int* A, int* numEdges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        int i = idx / N;
        int j = idx % N;
        if (A[i * N + j] == 1) {
            atomicAdd(numEdges, 1);
        }
    }
}
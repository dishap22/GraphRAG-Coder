__global__ void edgeCount(const int* A, int* numEdges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        if (A[idx] == 1) {
            atomicAdd(numEdges, 1);
        }
    }
}
__global__ void edgeCount(const int* A, size_t N, int* numEdges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < N; i += stride) {
        for (size_t j = i + 1; j < N; j++) {
            if (A[i * N + j] == 1) {
                atomicAdd(numEdges, 1);
            }
        }
    }
}
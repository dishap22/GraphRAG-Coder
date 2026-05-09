__global__ void componentCount(const int* A, size_t N, int* numComponents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int id = idx * N + idy;

    if (id < N * N) {
        if (A[id] == 1) {
            atomicAdd(numComponents, 1);
        }
    }
}
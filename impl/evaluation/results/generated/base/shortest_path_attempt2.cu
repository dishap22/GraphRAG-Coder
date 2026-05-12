__global__ void shortestPathLength(const int*A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int i = idx;
        int j = i;
        int k = i;
        int min = A[i * N + j];
        while (j != source) {
            k = A[k * N + j];
            if (A[k * N + j] < min) {
                min = A[k * N + j];
            }
            j = k;
        }
        if (j == dest) {
            atomicAdd(pathLength, min);
        }
    }
}
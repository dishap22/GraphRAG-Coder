__global__ void shortestPathLength(const int* A, size_t N, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int i = idx;
        int j = source;
        int k = dest;
        int pathLength_i = A[i * N + j];
        int pathLength_j = A[j * N + k];
        int pathLength_ij = A[i * N + k];
        if (pathLength_i != -1 && pathLength_j != -1 && pathLength_ij != -1) {
            if (pathLength_i + pathLength_j < pathLength_ij) {
                pathLength[i] = pathLength_i + pathLength_j;
            } else {
                pathLength[i] = pathLength_ij;
            }
        } else {
            pathLength[i] = -1;
        }
    }
}
__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int sum = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                sum++;
            }
        }
        if (idx == source) {
            pathLength[source] = 0;
        } else if (idx == dest) {
            pathLength[dest] = 0;
        } else {
            pathLength[idx] = sum;
        }
    }
}
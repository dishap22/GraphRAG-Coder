__global__ void shortestPathLength(const int* A, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int length = 0;
        int current = idx;
        while (current != source) {
            length++;
            current = A[current * N + current];
        }
        if (current == dest) {
            pathLength[idx] = length;
        }
    }
}
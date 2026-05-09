__global__ void shortestPathLength(const int* A, size_t N, int source, int dest, int* pathLength) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int min_path = INT_MAX;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                int path = 1;
                int current = idx;
                while (current != source) {
                    for (int j = 0; j < N; j++) {
                        if (A[current * N + j] == 1 && A[j * N + i] == 1) {
                            path++;
                            current = j;
                            break;
                        }
                    }
                }
                if (path < min_path) {
                    min_path = path;
                }
            }
        }
        if (idx == dest) {
            pathLength[0] = min_path;
        }
    }
}
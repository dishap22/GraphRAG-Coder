__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentSize = 0;
        int* visited = (int*)malloc(N * sizeof(int));
        for (int i = 0; i < N; i++) {
            visited[i] = 0;
        }
        largestComponentSize[0] = 0;
        largestComponentSize[1] = 0;

        int currentComponentSize = 0;
        int currentComponentStart = idx;
        visited[idx] = 1;
        componentSize++;

        while (1) {
            int nextVertex = -1;
            for (int i = 0; i < N; i++) {
                if (A[idx * N + i] == 1 && visited[i] == 0) {
                    nextVertex = i;
                    break;
                }
            }
            if (nextVertex == -1) {
                break;
            }
            visited[nextVertex] = 1;
            currentComponentSize++;
            idx = nextVertex;
        }

        if (currentComponentSize > largestComponentSize[0]) {
            largestComponentSize[1] = largestComponentSize[0];
            largestComponentSize[0] = currentComponentSize;
        } else if (currentComponentSize > largestComponentSize[1]) {
            largestComponentSize[1] = currentComponentSize;
        }

        free(visited);
    }
}
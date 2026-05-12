__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int componentSize = 1;
        int currentVertex = idx;
        int currentComponentSize = 1;
        bool visited[N];
        for (int i = 0; i < N; i++) {
            visited[i] = false;
        }
        visited[currentVertex] = true;
        while (true) {
            int nextVertex = -1;
            for (int i = 0; i < N; i++) {
                if (A[currentVertex * N + i] == 1 && !visited[i]) {
                    nextVertex = i;
                    break;
                }
            }
            if (nextVertex == -1) {
                break;
            }
            visited[nextVertex] = true;
            currentComponentSize++;
            currentVertex = nextVertex;
        }
        if (currentComponentSize > *largestComponentSize) {
            *largestComponentSize = currentComponentSize;
        }
    }
}
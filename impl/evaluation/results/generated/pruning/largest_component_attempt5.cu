__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int max_component_size = 0;
        for (int i = 0; i < N; i++) {
            if (A[idx * N + i] == 1) {
                int component_size = 0;
                for (int j = 0; j < N; j++) {
                    if (A[i * N + j] == 1) {
                        component_size++;
                    }
                }
                if (component_size > max_component_size) {
                    max_component_size = component_size;
                }
            }
        }
        largestComponentSize[0] = max_component_size;
    }
}
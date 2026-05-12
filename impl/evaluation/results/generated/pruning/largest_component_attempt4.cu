__global__ void largestComponent(const int* A, size_t N, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int largest = A[idx];
        int count = 1;
        for (int i = idx + 1; i < N; i++) {
            if (A[i] == largest) {
                count++;
            }
        }
        if (count > *largestComponentSize) {
            *largestComponentSize = count;
        }
    }
}
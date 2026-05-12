__global__ void largestComponent(const int* A, int* largestComponentSize) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        int componentSize = 1;
        int j = i;
        while (A[j] != 0) {
            j = A[j];
            componentSize++;
        }
        if (componentSize > *largestComponentSize) {
            *largestComponentSize = componentSize;
        }
    }
}
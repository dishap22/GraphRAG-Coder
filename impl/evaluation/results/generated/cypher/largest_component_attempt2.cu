__global__ void largestComponent(const int* A, int* largestComponentSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx < N && idy < N) {
        int val = A[idx + idy * N];
        if (val == 1) {
            largestComponentSize[0]++;
        }
    }
}
__global__ void maxDegree(const int* A, size_t N, int* maxDegree) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int blockSize = blockDim.x * gridDim.x;

    int localMaxDegree = 0;

    for (int i = idx; i < N; i += blockSize) {
        int degree = 0;
        for (int j = 0; j < N; j++) {
            if (A[i * N + j] == 1) {
                degree++;
            }
        }
        localMaxDegree = (degree > localMaxDegree) ? degree : localMaxDegree;
    }

    __shared__ int sharedMaxDegree;
    if (threadIdx.x == 0) {
        sharedMaxDegree = localMaxDegree;
    }
    __syncthreads();

    if (threadIdx.x < blockDim.x / 2) {
        if (sharedMaxDegree < localMaxDegree) {
            sharedMaxDegree = localMaxDegree;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicMax(maxDegree, sharedMaxDegree);
    }
}
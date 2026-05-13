__global__ void componentCount(const int *A, size_t N, int *numComponents) {
    // Shared memory for labels, size N. 
    // This assumes the kernel is launched such that N nodes fit in shared memory.
    extern __shared__ int labels[];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // 1. Initialize labels: each node starts as its own component representative.
    // Only one thread per node (where j == 0) performs the initialization.
    if (i < N && j == 0) {
        labels[i] = i;
    }
    __syncthreads();

    // 2. Union step: every thread (i, j) checks if there is an edge between node i and node j.
    // If an edge exists, we perform an atomicMin to link the components.
    if (i < N && j < N && A[i * N + j] == 1) {
        atomicMin(&labels[i], (int)j);
    }
    __syncthreads();

    // 3. Pointer jumping: ensure all nodes in a component point to the same root (the minimum index).
    // We iterate to ensure convergence within the component.
    for (int k = 0; k < (int)N; k++) {
        if (i < N && j == 0) {
            labels[i] = labels[labels[i]];
        }
        __syncthreads();
    }

    // 4. Count roots: a node is a root if its label still points to itself.
    // Only one thread per node (where j == 0) checks and increments the global counter.
    if (i < N && j == 0) {
        if (labels[i] == i) {
            atomicAdd(numComponents, 1);
        }
    }
}
__global__ void componentCount(const int *A, size_t N, int *numComponents) {
    // Shared memory to store the component label for each node.
    // The caller must provide N * sizeof(int) bytes of shared memory.
    extern __shared__ int labels[];
    __shared__ bool changed;

    // Calculate global thread coordinates and local thread ID.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int blockSize = blockDim.x * blockDim.y;

    // 1. Initialize labels: each node starts as its own component.
    // This loop ensures all N nodes are initialized even if blockSize < N.
    for (int k = tid; k < (int)N; k += blockSize) {
        labels[k] = k;
    }
    if (tid == 0) {
        changed = true;
    }
    __syncthreads();

    // 2. Union step: for every edge (i, j) in the adjacency matrix,
    // perform an atomic minimum to merge the components.
    // Since the graph is undirected, A[i][j] and A[j][i] will both trigger updates.
    if (i < (int)N && j < (int)N) {
        if (A[i * N + j] != 0) {
            atomicMin(&labels[i], (int)j);
        }
    }
    __syncthreads();

    // 3. Pointer jumping (Label Propagation): iteratively update labels
    // until every node in a connected component points to the same root (the minimum index).
    while (changed) {
        if (tid == 0) {
            changed = false;
        }
        __syncthreads();
        for (int k = tid; k < (int)N; k += blockSize) {
            int old_label = labels[k];
            int new_label = labels[old_label];
            if (new_label != old_label) {
                labels[k] = new_label;
                changed = true;
            }
        }
        __syncthreads();
    }

    // 4. Count roots: a node is a root if its label still points to itself.
    // Only one thread performs the final count and writes to the output.
    if (tid == 0) {
        int count = 0;
        for (int k = 0; k < (int)N; k++) {
            if (labels[k] == k) {
                count++;
            }
        }
        *numComponents = count;
    }
}
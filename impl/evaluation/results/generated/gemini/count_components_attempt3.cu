__global__ void componentCount(const int *A, size_t N, int *numComponents) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Shared memory workspace for parent pointers (assuming N <= 1024)
    __shared__ int parent[1024];

    // 1. Initialize the parent array and the component counter
    if (i < N && j == 0) {
        parent[i] = i;
    }
    if (i == 0 && j == 0) {
        *numComponents = 0;
    }

    // Synchronize to ensure initialization is complete
    __syncthreads();

    if (i < N && j < N) {
        // 2. Perform Union-Find using the Gao-Cox algorithm for parallel union
        if (A[i * N + j] == 1 && i < j) {
            int rootI = i;
            int rootJ = j;
            while (rootI != rootJ) {
                int high = rootI > rootJ ? rootI : rootJ;
                int low = rootI < rootJ ? rootI : rootJ;

                // Atomically link the higher-indexed root to the lower-indexed root
                int old = atomicMin(&parent[high], low);

                if (old == high) {
                    // Successfully linked
                    break;
                } else {
                    // Already linked to something else, update and try again
                    rootI = old;
                    rootJ = low;
                }
            }
        }
    }

    // Synchronize to ensure all union operations are complete
    __syncthreads();

    // 3. Count the number of roots (nodes where parent[i] == i)
    if (i < N && j == 0) {
        // Perform pointer jumping to find the final root for node i
        int curr = i;
        while (parent[curr] != curr) {
            curr = parent[curr];
        }
        // If the node is its own root, it represents a unique component
        if (curr == i) {
            atomicAdd(numComponents, 1);
        }
    }
}
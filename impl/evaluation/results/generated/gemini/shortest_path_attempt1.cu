__global__ void shortestPathLength(const int *A, size_t N, int source, int dest, int *pathLength) {
    // Shared memory to store distances from the source to all nodes.
    // We assume N is small enough to fit in shared memory (e.g., N <= 1024).
    __shared__ int dist[1024];

    // Identify the thread's row (i) and column (j) in the NxN grid.
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    // Initialize the distance array using the first row of threads.
    if (i == 0 && j < N) {
        dist[j] = (j == source) ? 0 : 1000000;
    }

    // Synchronize to ensure all distances are initialized before starting updates.
    __syncthreads();

    // Perform the Bellman-Ford update N times.
    // In each iteration, every thread (i, j) checks if the edge A[i][j] can improve dist[j].
    for (int k = 0; k < N; k++) {
        if (i < N && j < N && A[i * N + j] > 0) {
            int d_i = dist[i];
            if (d_i != 1000000) {
                atomicMin(&dist[j], d_i + 1);
            }
        }
        // Synchronize after each iteration to propagate updates.
        __syncthreads();
    }

    // The first thread writes the final result for the destination node.
    if (i == 0 && j == 0) {
        *pathLength = dist[dest];
    }
}
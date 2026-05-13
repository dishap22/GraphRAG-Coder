__global__ void largestComponent(const int *A, size_t N, int *largestComponentSize) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize the result only once
    if (i == 0 && j == 0) {
        *largestComponentSize = 0;
    }

    // Ensure all threads in the grid have a chance to see the initialization
    // Note: Global synchronization is not natively supported across blocks in a single kernel,
    // but for this specific logic, atomicMax handles the updates correctly.

    // Each thread (i, 0) computes the size of the component containing vertex i
    if (i < N && j == 0) {
        // Allocate local memory for BFS
        // In CUDA, malloc within a kernel allocates from a device-side heap
        int *visited = (int *)malloc(N * sizeof(int));
        int *queue = (int *)malloc(N * sizeof(int));

        if (visited != NULL && queue != NULL) {
            // Initialize visited array
            for (size_t k = 0; k < N; k++) {
                visited[k] = 0;
            }

            int head = 0;
            int tail = 0;
            int count = 0;

            // Start BFS from vertex i
            queue[tail++] = i;
            visited[i] = 1;

            while (head < tail) {
                int u = queue[head++];
                count++;

                // Explore neighbors of vertex u
                for (size_t v = 0; v < N; v++) {
                    // Check if there is an edge and vertex v hasn't been visited
                    if (A[u * N + v] != 0 && !visited[v]) {
                        visited[v] = 1;
                        queue[tail++] = (int)v;
                    }
                }
            }

            // Atomically update the largest component size found so far
            atomicMax(largestComponentSize, count);
        }

        // Free allocated memory
        if (visited != NULL) free(visited);
        if (queue != NULL) free(queue);
    }
}
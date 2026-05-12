#include <iostream>
#include <vector>
#include <queue>
#include <omp.h>

using namespace std;

vector<int> largestComponent(vector<int> const&A, size_t N) {
    vector<int> edgeMap(N, -1);
    vector<int> vertexMap(N, -1);

    // Initialize the edgeMap and vertexMap
    for (size_t i = 0; i < N; ++i) {
        edgeMap[i] = i;
        vertexMap[i] = i;
    }

    // Perform the OpenMP parallelization
    #pragma omp parallel
    {
        // Perform the BFS traversal for each connected component
        #pragma omp for
        for (size_t i = 0; i < N; ++i) {
            if (vertexMap[i] == i) {
                queue<int> q;
                q.push(i);
                int componentSize = 0;

                while (!q.empty()) {
                    int u = q.front();
                    q.pop();
                    componentSize++;

                    for (size_t v = 0; v < N; ++v) {
                        if (A[u * N + v] == 1 && vertexMap[v] == -1) {
                            vertexMap[v] = i;
                            q.push(v);
                        }
                    }
                }

                // Update the edgeMap
                for (size_t j = 0; j < N; ++j) {
                    if (vertexMap[j] == i) {
                        edgeMap[j] = i;
                    }
                }
            }
        }
    }

    return edgeMap;
}
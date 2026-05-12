int shortestPathLength(std::vector<int>const&A, size_tN, intsource, intdest){
    std::vector<int>dist(N, INT_MAX);
    dist[source] = 0;

    #pragma omp parallel for
    for(int i = 0; i < N; i++){
        for(int j = 0; j < N; j++){
            if(A[i][j] == 1 && dist[i] != INT_MAX){
                #pragma omp atomic
                dist[j] = std::min(dist[j], dist[i] + 1);
            }
        }
    }

    return dist[dest];
}
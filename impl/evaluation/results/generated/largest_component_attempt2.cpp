int largestComponent(std::vector<int>const&A,size_tN){
    std::vector<int>parent(N, -1);
    std::vector<int>rank(N, 0);
    int max_size = 0;

    #pragma omp parallel for
    for (int i = 0; i < N; i++){
        if (parent[i] == -1){
            int size = 0;
            std::vector<int>component;
            dfs(i, A, parent, rank, size, component);
            #pragma omp critical
            {
                if (size > max_size){
                    max_size = size;
                }
            }
        }
    }

    return max_size;
}
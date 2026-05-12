int componentCount(vector<int> const&A, size_t N){
    vector<int> visited(N, 0);
    int count = 0;
    #pragma omp parallel for
    for(int i = 0; i < N; i++){
        if(visited[i] == 0){
            #pragma omp task
            {
                visited[i] = 1;
                for(int j = 0; j < N; j++){
                    if(A[i*N+j] == 1 && visited[j] == 0){
                        visited[j] = 1;
                    }
                }
            }
            count++;
        }
    }
    return count;
}
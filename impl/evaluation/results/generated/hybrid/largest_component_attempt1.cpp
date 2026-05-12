int largestComponent(std::vector<int>const&A,size_tN){
    std::vector<int>visited(N,0);
    int max_size = 0;
#pragma omp parallel for reduction(max:max_size)
    for(int i=0;i<N;i++){
        if(!visited[i]){
            std::queue<int>q;
            q.push(i);
            visited[i] = 1;
            int size = 0;
            while(!q.empty()){
                int u = q.front();
                q.pop();
                size++;
                for(int v=0;v<N;v++){
                    if(A[u*N+v] && !visited[v]){
                        q.push(v);
                        visited[v] = 1;
                    }
                }
            }
            max_size = std::max(max_size,size);
        }
    }
    return max_size;
}
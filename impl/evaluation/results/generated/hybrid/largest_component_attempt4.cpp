int largestComponent(std::vector<int>const&A,size_tN){    int numComponents = 0;    vector<int> visited(N, 0);    for(int i = 0; i < N; i++){        if(visited[i] == 0){            int componentSize = 0;
#pragma omp parallel for reduction(+:componentSize) shared(A, visited)
<
#pragma omp parallel for reduction(+:componentSize) shared(A, visited)#>
            for(int j = 0; j < N; j++){
                if(A[i*N+j] == 1 && visited[j] == 0){
                    componentSize++;
                    visited[j] = 1;
                    queue<int> q;
                    q.push(j);
                    while(!q.empty()){
                        int curr = q.front();
                        q.pop();
                        for(int k = 0; k < N; k++){
                            if(A[curr*N+k] == 1 && visited[k] == 0){
                                q.push(k);
                                visited[k] = 1;
                            }
                        }
                    }
                }
            }
            numComponents++;
        }
    }
    return numComponents;
}
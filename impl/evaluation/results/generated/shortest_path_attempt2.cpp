int shortestPathLength(std::vector<int>const&A,size_tN,intsource,intdest){
    std::vector<int>dist(N,INT_MAX);
    std::vector<int>parent(N,-1);
    std::queue<int>q;

    dist[source]=0;
    q.push(source);

    while(!q.empty()){
        int u=q.front();
        q.pop();

        for(int v=0;v<N;v++){
            if(A[u*N+v]==1 && dist[v]==INT_MAX){
                dist[v]=dist[u]+1;
                parent[v]=u;
                q.push(v);
            }
        }
    }

    return dist[dest];
}
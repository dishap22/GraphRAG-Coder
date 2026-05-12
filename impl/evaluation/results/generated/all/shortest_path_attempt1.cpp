int shortestPathLength(vector<int>const&A,size_tN,intsource,intdest){    vector<int>distance(N,INT_MAX);    vector<int>parent(N,-1);    distance[source]=0;    parent[source]=source;
#pragma omp parallel for schedule(static)
#pragma omp single
    for(int i=0;i<N;i++){
#pragma omp task
        for(int u=0;u<N;u++){
#pragma omp task
            for(int v=0;v<N;v++){    if(A[u*N+v]==1){    if(distance[u]+1<distance[v]){
#pragma omp atomic
                distance[v]=distance[u]+1;
#pragma omp atomic
                parent[v]=u;        }    }    }    }    }    int current=dest;    vector<int>path;    while(current != source){        path.push_back(current);        current=parent[current];    }    path.push_back(source);    reverse(path.begin(),path.end());    return path.size();}
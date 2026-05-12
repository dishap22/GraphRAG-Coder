int shortestPathLength(vector<int>const&A,size_tN,intsource,intdest){int INF=numeric_limits<int>::max();vector<int>dist(N,INF);dist[source]=0;
#pragma omp parallel for schedule(static) num_threads(4) shared(A,N,source,dist) private(i) for(int i=0;i<N;i++)if(dist[i]==INF)
#pragma omp task firstprivate(i) shared(A,N,dist,source) for(int j=0;j<N;j++)if(A[i*N+j]==1)
#pragma omp atomic update(dist[j]) if(dist[j]==INF)dist[j]=dist[i]+1;
#pragma omp taskwait}
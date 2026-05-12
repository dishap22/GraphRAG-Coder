int edgeCount(std::vector<int>const&A,size_tN){int count=0;
#pragma omp parallel for reduction(+:count) shared(A,N) private(i,j) for(i=0;i<N;i++){for(j=0;j<N;j++){if(A[i*N+j]==1)count++;}}}
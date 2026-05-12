int largestComponent(vector<int>const&A,size_tN){    int numVertices = A.size();    vector<int>componentSizes(numVertices, 0);    vector<int>componentMap(numVertices, -1);    int componentID = 0;
#pragma omp parallel for shared(A, componentSizes, componentMap, componentID)
<
#pragma omp parallel for shared(A, componentSizes, componentMap, componentID)>
    for(int i = 0; i < numVertices; i++){
        if(componentMap[i] == -1){
            queue<int>q;
            q.push(i);
            componentMap[i] = componentID;
            while(!q.empty()){
                int currVertex = q.front();
                q.pop();
                for(int j = 0; j < numVertices; j++){
                    if(A[currVertex][j] == 1 && componentMap[j] == -1){
                        q.push(j);
                        componentMap[j] = componentID;
                    }
                }
            }
            componentID++;
        }
    }
    int maxSize = 0;
    for(int i = 0; i < numVertices; i++){
        if(componentMap[i] != -1){
            componentSizes[componentMap[i]]++;
            maxSize = max(maxSize, componentSizes[componentMap[i]]);
        }
    }
    return maxSize;
}
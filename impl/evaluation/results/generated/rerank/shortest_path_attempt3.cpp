int shortestPathLength(std::vector<int>const&A,size_tN,intsource,intdest){
            std::vector<int> dist(N, std::numeric_limits<int>::max());
            dist[source] = 0;
            std::queue<int> Q;
            Q.push(source);
            while (!Q.empty()) {
                int u = Q.front(); Q.pop();
                for (int v = 0; v < N; v++) {
                    if (A[u][v] && dist[u] + 1 < dist[v]) {
                        dist[v] = dist[u] + 1;
                        Q.push(v);
                    }
                }
            }
            return dist[dest];
        }
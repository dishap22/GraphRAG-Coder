// Function to perform BFS
void BFS(vector<vector<int>>& graph, int source, vector<bool>& visited, vector<int>& distance) {
    queue<int> q;
    q.push(source);
    visited[source] = true;
    distance[source] = 0;

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        #pragma omp parallel for
        for (int v : graph[u]) {
            if (!visited[v]) {
                q.push(v);
                visited[v] = true;
                distance[v] = distance[u] + 1;
            }
        }
    }
}

int main() {
    // Input graph
    vector<vector<int>> graph = {{1, 2}, {0, 2, 3}, {0, 1}, {1, 3}, {1, 2}};
    int n = graph.size();

    // Initialize visited and distance arrays
    vector<bool> visited(n, false);
    vector<int> distance(n, -1);

    // Perform BFS
    BFS(graph, 0, visited, distance);

    // Print results
    for (int i = 0; i < n; i++) {
        cout << "Distance from " << i << " to all other vertices: " << distance[i] << endl;
    }

    return 0;
}
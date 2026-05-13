int shortestPathLength(std::vector<int> const& A, size_t N, int source, int dest) {
    if (source == dest) return 0;
    if (N == 0 || source < 0 || (size_t)source >= N || dest < 0 || (size_t)dest >= N) return -1;

    std::vector<int> dist(N, -1);
    dist[source] = 0;

    std::vector<int> frontier;
    frontier.push_back(source);

    int level = 0;
    while (!frontier.empty() && dist[dest] == -1) {
        std::vector<int> next_frontier;
        size_t frontier_size = frontier.size();
#pragma omp parallel
        {
            std::vector<int> local_frontier;
#pragma omp for nowait
            for (size_t i = 0; i < frontier_size; ++i) {
                int u = frontier[i];
                for (size_t v = 0; v < N; ++v) {
                    if (A[(size_t)u * N + v] != 0) {
                        int v_dist;
#pragma omp atomic read
                        v_dist = dist[v];

                        if (v_dist == -1) {
                            bool updated = false;
#pragma omp critical(dist_update)
                            {
                                if (dist[v] == -1) {
                                    dist[v] = level + 1;
                                    updated = true;
                                }
                            }
                            if (updated) {
                                local_frontier.push_back((int)v);
                            }
                        }
                    }
                }
            }
#pragma omp critical(frontier_merge)
            {
                next_frontier.insert(next_frontier.end(), local_frontier.begin(), local_frontier.end());
            }
        }
        frontier = std::move(next_frontier);
        level++;
    }

    return dist[dest];
}
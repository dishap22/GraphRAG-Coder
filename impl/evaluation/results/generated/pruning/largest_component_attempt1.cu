void largestComponent(const int*A, int*largestComponentSize, int*componentSizes) {
    int* componentMap = (int*)malloc(N * sizeof(int));
    int* componentSizes = (int*)malloc(N * sizeof(int));
    int* componentSizes_temp = (int*)malloc(N * sizeof(int));
    int* componentMap_temp = (int*)malloc(N * sizeof(int));

    int i, j;
    for (i = 0; i < N; i++) {
        componentMap[i] = -1;
        componentSizes[i] = 0;
    }

    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            if (A[i * N + j] == 1) {
                if (componentMap[i] == -1) {
                    componentMap[i] = j;
                    componentSizes[j]++;
                } else {
                    int k = componentMap[i];
                    while (k != -1) {
                        componentMap[k] = j;
                        k = componentMap[k];
                    }
                    componentSizes[j]++;
                }
            }
        }
    }

    for (i = 0; i < N; i++) {
        componentSizes_temp[i] = componentSizes[i];
        componentMap_temp[i] = componentMap[i];
    }

    int maxComponentSize = 0;
    for (i = 0; i < N; i++) {
        if (componentSizes_temp[i] > maxComponentSize) {
            maxComponentSize = componentSizes_temp[i];
        }
    }

    *largestComponentSize = maxComponentSize;
}
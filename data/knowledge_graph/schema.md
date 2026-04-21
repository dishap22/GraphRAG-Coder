# GraphRAG Knowledge Graph Schema

## 1. Node Entity Types

| Entity Type | Description | Examples |
| :--- | :--- | :--- |
| **Graph Property** | Represents the structural or mathematical characteristics of the input graph data. | Power-law degree distribution, high graph diameter, sparsity, scale-free structure, bipartite. |
| **Performance Bottleneck** | Represents the hardware or software constraints that degrade parallel performance during execution. | Thread load imbalance, cache thrashing, memory bandwidth saturation, high synchronization overhead, false sharing. |
| **Optimization Strategy** | Represents the high-level algorithmic approach, data structure choice, or scheduling paradigm designed to resolve a bottleneck. | Direction-optimizing traversal, vertex sorting/reordering, degree-aware work stealing, cache-blocking, NUMA-aware allocation. |
| **Architecture Target** | Represents the specific hardware component or subsystem of the CPU architecture being utilized or optimized for. | L1/L2/L3 Cache hierarchy, NUMA nodes, AVX-512 SIMD registers, memory controllers, multi-core CPU threads. |
| **Implementation Idiom** | Represents the low-level, concrete code patterns, APIs, or parallel constructs used to build the strategy. | `#pragma omp parallel for schedule(dynamic)`, lock-free atomics, thread-local storage buffers, CSR (Compressed Sparse Row) array iterations. |
| **Explanatory Metadata** | Represents contextual information, theoretical bounds, or human-readable rationale associated with a specific implementation. | Big-O time/space complexity, hardware requirements, thread-safety warnings, reference literature. |

## 2. Relational Edges (Triplets)

- **[Graph Property] -> Causes -> [Performance Bottleneck]**
    - *Semantics*: A specific trait of the graph naturally leads to a performance issue on parallel hardware.
    - *Example*: A power-law degree distribution **Causes** thread load imbalance.
- **[Graph Property] -> Indicates -> [Optimization Strategy]**
    - *Semantics*: A graph's structure hints at a specific high-level approach that will be efficient.
    - *Example*: High density **Indicates** a dense-array/bitmap traversal strategy.
- **[Performance Bottleneck] -> Guides_Selection_Of -> [Optimization Strategy]**
    - *Semantics*: Identifying a specific limitation drives the choice of an algorithmic workaround.
    - *Example*: High synchronization overhead **Guides_Selection_Of** asynchronous/relaxed consistency algorithms.
- **[Optimization Strategy] -> Mitigates -> [Performance Bottleneck]**
    - *Semantics*: The chosen algorithmic approach directly reduces or eliminates the performance penalty.
    - *Example*: Degree-aware task scheduling **Mitigates** thread load imbalance.
- **[Optimization Strategy] -> Applies_To -> [Architecture Target]**
    - *Semantics*: The high-level strategy is designed specifically for a certain hardware subsystem.
    - *Example*: NUMA-aware allocation **Applies_To** NUMA nodes.
- **[Optimization Strategy] -> Realized_By -> [Implementation Idiom]**
    - *Semantics*: The theoretical strategy is translated into actual code using this specific pattern.
    - *Example*: Work-stealing is **Realized_By** OpenMP `#pragma omp task`.
- **[Implementation Idiom] -> Targets -> [Architecture Target]**
    - *Semantics*: The specific code construct explicitly dictates behavior on a hardware component.
    - *Example*: Vector intrinsics **Target** AVX-512 SIMD registers.
- **[Implementation Idiom] -> Has_Context -> [Explanatory Metadata]**
    - *Semantics*: The code pattern has associated documentation or theoretical constraints.
    - *Example*: A lock-free queue implementation **Has_Context** regarding its $O(1)$ enqueue time complexity.

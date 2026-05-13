#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [GraphRAG-Coder: Knowledge Graph Augmented SLMs for High Performance Graph Kernels],
  abstract: [
    The development of efficient parallel code for High-Performance Computing (HPC) remains a challenge for Small Language Models (SLMs) due to their limited parametric knowledge of specialized optimization patterns and hardware-aware synchronization primitives. This paper presents GraphRAG-Coder, a retrieval-augmented generation framework that leverages a domain-specific knowledge graph to ground SLMs in structured HPC expertise. We introduce a multi-stage retrieval pipeline consisting of hybrid semantic-structural search, flow-based context pruning via Personalized PageRank, and reliability-driven reranking to provide high-density, algorithmically relevant context.

    We evaluate our approach using a 1.3B parameter HPC-specialized model on parallel graph kernel generation tasks in OpenMP and CUDA. Keyword-based and hybrid semantic-structural retrieval achieved the strongest OpenMP first-attempt reliability, improving OpenMP Pass\@1 from 0.20 to 0.60. The full GraphRAG-Coder pipeline, combining pruning and reliability reranking, achieved the strongest CUDA Pass\@1 of any configuration (0.40), demonstrating that post-retrieval context ordering can unlock first-attempt correctness on problems that simpler retrieval strategies cannot solve. We show that explicit structural knowledge can effectively bridge the parametric gap in SLMs, and that the choice of retrieval architecture has a significant, problem-dependent effect on generation quality — offering a computationally efficient alternative to massive multi-agent LLM systems for specialized HPC programming.
  ],
  authors: (
    (
      name: "Disha Pant",
      organization: [CSG, IIIT Hyderabad],
      email: "disha.pant@students.iiit.ac.in"
    ),
    (
      name: "Sachi Thonse Rao",
      organization: [CSTAR, IIIT Hyderabad],
      email: "sachi.rao@students.iiit.ac.in"
    ),
    (
      name: "Kishore Kothapalli",
      organization: [CSTAR, IIIT Hyderabad],
      email: "kkishore@iiit.ac.in"
    ),
    (
      name: "Suresh Purini",
      organization: [CSG, IIIT Hyderabad],
      email: "suresh.purini@iiit.ac.in"
    ),
  ),
  index-terms: ("High-Performance Computing", "Graphs", "Knowledge Graphs", "SLMs"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction
Recent advances in Large Language Models (LLMs) have demonstrated strong capabilities in automated code generation, optimization, and scientific programming tasks. In the domain of High Performance Computing (HPC), researchers have increasingly explored agentic workflows, wherein an LLM iteratively generates, evaluates and refines code, using compiler feedback, correctness tests, and performance metrics. Our previous semester's  work followed this paradigm.

This approach demonstrated that LLMs can successfully discover optimisation strategies, including cache-aware tiling, vectorisation, loop unrolling, data packing, and Fused Multiply-Add (FMA) optimizations. However, the work also exposed an important limitation of current LLM-centric systems.

Agentic LLM pipelines are computationally expensive. They require repeated inference calls, long contexts with historical iterations, and substantial hardware resources for both generation and evaluation. These costs become especially significant in HPC workflows, where optimisation often requires many cycles of refinement. Maintaining iterative histories, roofline analyses, cache statistics, and evaluation feedback further increases both latency and memory requirements.

These limitations motivate the exploration of Small Language Models (SLMs) as an alternative for HPC code generation tasks. Compared to large frontier models, SLMs offer lower inference cost, reduced memory consumption, faster execution, and improved deployability in resource-constrained environments. However, their smaller parameter capacity makes it challenging to encode extensive domain-specific knowledge internally, particularly for specialised HPC optimisation techniques and parallel programming patterns.

To address this challenge, this work explores a Retrieval-Augmented Generation (RAG) framework, built around a domain-specific knowledge graph for HPC code generation. Instead of relying solely on parametric knowledge, the proposed system retrieves relevant performance-related insights from a structured knowledge graph, and injects this information into the generation pipeline.

Unlike prior knowledge-graph approaches that primarily focus on repository structure or software dependency relationships, our design focuses on capturing HPC-specific optimisation knowledge, and the relationships between graph properties, performance bottlenecks, hardware-aware optimisation strategies, and implementation techniques. In particular, this work focuses on graph-based parallel workloads, where memory access patterns, synchronization behaviour, workload balancing, and frontier management significantly influence performance.

The primary goal of this research is to investigate whether augmenting a 1.3B parameter HPC-oriented SLM with structured retrieval and knowledge graph driven context can improve the quality of generated parallel code while maintaining the efficiency advantages of smaller models. More broadly, this work explores whether explicit external knowledge representations can serve as an effective alternative to relying solely on increasingly larger language models for specialised HPC programming tasks.

Our contributions are:
- We construct a domain-specific HPC knowledge graph encoding graph algorithms, synchronization strategies, memory hierarchies, and optimization patterns.
- We propose a multi-stage GraphRAG retrieval pipeline combining hybrid semantic-structural retrieval, flow-based pruning, and reliability-driven reranking.
- We evaluate the impact of retrieval architecture on HPC graph kernel generation using HPC-Coder-1.3B across OpenMP and CUDA workloads.
- We provide an ablation analysis demonstrating tradeoffs between first-attempt correctness and eventual solvability across retrieval configurations.

= Background and Related Work <sec:bg>

== Knowledge Graphs for Code Generation
Recent research has explored the use of Knowledge Graphs (KGs) and structured retrieval systems to augment language models for software engineering and code generation tasks. A key motivation behind these approaches is that language models often struggle with large codebases, complex dependencies, and domain specific reasoning, while structured external knowledge can provide more precise and controllable context.

One line of work #cite(<Athale_2025>) focuses on repository-level code generation using knowledge graphs constructed from software structure. In these systems, source code is decomposed into entities such as classes, methods, functions, and attributes using Abstract Syntax Tree (AST) parsing. Relationships between these entities are then represented within a graph structure. Additional semantic information, including documentation, comments, and LLM-generated descriptions of code intent, is also incorporated in the graph. Retrieval is performed using a hybrid approach combining lexical search over identifiers, and semantic vector retrieval over embedded documentation. Relevant nodes are then expanded through graph traversal and pruned before being supplied to the language model as contextual information.

Another related direction #cite(<saberi2025contextaugmentedcodegenerationusing>) investigates programmable knowledge graphs for Retrieval-Augmented Generation (RAG). These approaches represent code and documentation as Directed Acyclic Graphs (DAGs), where nodes may correspond to classes, functions, documentation. To reduce noise, retrieved nodes are filtered based on semantic similarity to the query. Multiple candidate generations are then produced under different retrieval settings and re-ranked using syntactic validation, runtime correctness checks, and semantic similarity to the original query in order to select the most relevant final output.

Knowledge Graphs have also been explored in the HPC domain for tasks such as automated test generation. HPCAgentTester #cite(<karanjai2025hpcagenttestermultiagentllmapproach>) constructs a knowledge graph encoding common HPC bugs, anti-patterns, testing heuristics, and parallel programming vulnerabilities extracted from papers, repositories, and programming standards. This graph is then queried to guide agents responsible for generating HPC-specific unit tests and verification logic.

While these prior works demonstrate the value of structured retrieval and graph-based augmentation, most existing approaches focus primarily on repository structure, software dependencies, or testing workflows. In contrast, our work focuses specifically on modelling HPC optimisation knowledge itself, by capturing relationships between graph properties, parallelisation strategies, and performance bottlenecks within a domain-specific ontology

== LLMs and Agentic AI for HPC
Alongside retrieval-based approaches, recent research has increasingly explored the use of LLMs and agentic AI systems for HPC code generation and optimisation. These systems typically employ iterative workflows, where a language model generates candidate implementations, evaluates correctness and performance, and refines the code using execution feedback.

Benchmarking efforts have highlighted both the capabilities and limitations of current language models for parallel programming tasks. _Can Large Language Models Write Parallel Code?_ #cite(<Nichols_2024>) introduces the ParEval benchmark for evaluating runtime performance and scalability of generated parallel code. The study demonstrates that language models perform substantially worse on parallel programming tasks compared to sequential code generation. Though larger closed-source models outperform smaller open-source models, even syntactically correct programs frequently fail to achieve scalable or efficient execution. The authors argue that specialised benchmarks and domain-adapted models are necessary for meaningful HPC code generation.

Repository-level HPC code generation provides additional challenges. _ParEval-Repo: A Benchmark Suite for Evaluating LLMs with Repository-level HPC Translation Tasks_ #cite(<davis2025parevalrepobenchmarksuiteevaluating>) introduces the ParEval benchmark for evaluating the performance of LLMs on repository-level HPC translation tasks, involving complex build systems and cross-file dependencies. While models achieve moderate success on small repositories, all evaluated approaches fail on larger applications, such as XSBench and SimpleMOC. The work identifies maintaining build systems, handling cross-file dependencies, and coordinating repository-wide consistency as major bottlenecks for current LLM-based systems. The study also observes that non-agentic approaches can sometimes outperform agentic frameworks when sufficient repository context is available.

More recent work has explored specialised agentic frameworks for HPC optimisation.  _GEAK: Introducing Triton Kernel AI Agent & Evaluation Benchmarks_ #cite(<wang2025geakintroducingtritonkernel>) demonstrates that Reflexion-style feedback loops, optimisation modules, and iterative refinement strategies can significantly improve the quality of generated HPC kernels. The work further emphasises the importance of realistic HPC benchmarks, strong correctness testing, and explicit knowledge injection mechanisms for improving code generation performance.

Similarly, _KernelBench: Can LLMs Write Efficient GPU Kernels?_ #cite(<ouyang2025kernelbenchllmswriteefficient>) investigates the ability of language models to generate efficient GPU kernels, highlighting the growing interest in performance-oriented evaluation benchmarks for HPC and accelerator programming workloads.

Collectively, these works demonstrate that while LLMs and agentic workflows show considerable promise for HPC code generation and optimisation, current systems still face substantial challenges in scalability, repository-level reasoning, parallel programming correctness, and hardware-aware optimisation. These limitations motivate the exploration of approaches that combine smaller specialised models with structured retrieval and external domain knowledge.

= Baseline Model
== HPC-Coder
To evaluate whether structured retrieval can improve the capabilities of Small Language Models for HPC code generation, we selected HPC-Coder-v2-1.3B #cite(<chaturvedi2024hpccoderv2studyingcodellms>) as the base generation model. HPC-Coder is a domain-specialized code generation model fine-tuned for parallel programming and high-performance computing tasks using the HPC-INSTRUCT dataset. The dataset contains approximately 120,000 instruction-response pairs covering multiple HPC-oriented languages and programming frameworks, including C, C++, CUDA, OpenMP, OpenCL, Chapel, and Fortran.

HPC-Coder is derived from DeepSeek-Coder models #cite(<guo2024deepseekcoderlargelanguagemodel>) and further fine-tuned on instruction-tuning datasets such as Magicoder-OSS-Instruct #cite(<wei2024magicoderempoweringcodegeneration>) and Evol-Instruct-Code #cite(<luo2025wizardcoderempoweringcodelarge>). Unlike general-purpose coding models, HPC-Coder is explicitly trained on parallel programming patterns and optimisation-oriented code generation tasks.

We selected the 1.3B parameter variant specifically to study the tradeoff between computational efficiency and domain-specific reasoning capability. Compared to larger frontier models, small HPC-specialized models offer lower inference cost, reduced memory usage, and improved deployability in resource-constrained environments. However, their smaller parameter capacity may limit their ability to internalize complex HPC optimisation knowledge and parallel algorithm design patterns. This makes HPC-Coder an appropriate testbed for evaluating whether external structured knowledge retrieval can compensate for these limitations.

== Benchmarking Methodology
Before introducing retrieval augmentation, we first benchmarked the baseline HPC-Coder model on parallel graph generation tasks in OpenMP and CUDA, derived from the ParEval benchmark suite in order to characterize its strengths and failure modes in HPC code generation. The model was configured to generate up to 5 iterative attempts per problem. However, crucially, the model did not receive detailed error traces or diagnostic feedback—each attempt was generated fresh with only the original problem statement, without information about why previous attempts failed. This baseline reflects the model's intrinsic capabilities without the benefit of explicit error-guided self-correction.

== Quantitative Results

 The goal of this baseline evaluation was to characterize the capabilities and limitations of a small HPC-specialized language model prior to introducing knowledge graph augmentation.

Our evaluation focused on compilation success, functional correctness, and the quality of generated parallelization strategies. In addition to measuring whether generated programs compiled successfully, we also examined whether the generated implementations demonstrated meaningful parallel execution semantics rather than superficial insertion of OpenMP or CUDA constructs.

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.20],
    [2.7],
    [
      edge_count — Success \
      highest_degree — Success (2 cycles) \
      largest_component — Success (5 cycles) \
      count_components — Validation Error \
      shortest_path — Compile Error
    ],

    [CUDA],
    [0.00],
    [N/A],
    [
      edge_count — Compile Error \
      highest_degree — Compile Error \
      largest_component — Compile Error \
      count_components — Compile Error \
      shortest_path — Compile Error
    ],
  ),
  caption: [Summary of HPC-Coder-v2-1.3B performance on graph-oriented OpenMP and CUDA workloads.]
)

== Qualitative Analysis of Generated Code

Our analysis of the generated code across multiple attempts reveals nuanced patterns in HPC-Coder's understanding of parallel programming concepts. While the model demonstrates competency in syntactically correct basic parallelization, significant gaps emerge in algorithm comprehension, data race awareness, and framework-specific idioms.

=== OpenMP: Partial Correctness with Race Conditions

The successful OpenMP cases (edge_count, highest_degree, and largest_component) demonstrate that HPC-Coder correctly understands:

- Basic parallel loop directives and their correct application to embarrassingly parallel workloads
- Reduction clause semantics for aggregation patterns
- Proper use of `#pragma omp parallel for reduction(+:count)` for thread-safe counting

However, failures in early attempts and the remaining failure cases reveal systematic weaknesses:

*Unsafe nested parallelization and data races:* The count_components implementation uses nested `#pragma omp parallel for` directives without synchronization on the shared `visited` vector. Multiple threads can simultaneously check and modify `visited[j]`, causing race conditions that manifest as validation errors. The model appears to treat each parallel loop independently without understanding their interaction.

*Incorrect memory access patterns:* The highest_degree kernel attempts 1D vector indexing on what should be a flattened 2D matrix (`A[i][j]` instead of `A[i*N+j]`). This indicates the model sometimes conflates the logical structure of the data with its physical memory layout, though it correctly uses flat indexing in the successful edge_count case.

*Algorithm semantics misunderstanding:* The shortest_path implementation uses a single parallel loop with atomic updates to a `dist` array, mimicking a Bellman-Ford relaxation. However, the single pass cannot converge to true shortest paths, and races on atomic operations don't guarantee correctness for this algorithm. The model conflates synchronization primitives with algorithmic correctness.

=== CUDA: Fundamental Semantic Gaps

The complete failure rate for CUDA code reveals deeper misunderstandings. Unlike OpenMP errors (which pass syntax validation but fail correctness tests), CUDA implementations often fail at compile-time, suggesting ill-formed kernels. More concerning are the semantic misunderstandings evident in code that would compile:

*Algorithmic inversion:* The component counting kernel assumes that adjacency matrix entries encode component IDs (`int componentId = A[idx]`), inverting the relationship between data and algorithm. This represents a fundamental confusion about the problem's input specification.

*Oversimplified problem solutions:* The shortest_path kernel counts direct edges between source and destination, conflating the existence of a path with its length. The largest_component kernel only examines a single row of the adjacency matrix, interpreting the 2D graph structure as a 1D sequence.

*Memory synchronization opacity:* While kernels use atomicAdd correctly for syntax, they lack the conceptual scaffolding for algorithms requiring barrier synchronization or multi-step reductions (e.g., finding connected components via BFS/DFS requires global memory coherence across kernel launches, which the model doesn't express).

=== Common Failure Modes and Model Limitations

Several patterns emerge across both frameworks:

1. *Parallelization-as-syntax:* The model treats `#pragma` directives and `__global__` keywords as surface-level syntax to insert rather than semantic directives that constrain execution. This is evident in over-nested OpenMP loops and atomicAdd misuse that doesn't ensure algorithm correctness.

2. *Memory model incompleteness:* For OpenMP, the model fails to reason about thread-safe access patterns. For CUDA, it omits host-device memory transfers, kernel grid configuration, and the fact that GPU kernels cannot perform dynamic graph traversal without inter-kernel communication.

3. *Graph algorithm specialization:* Graph algorithms inherently require complex control flow (DFS/BFS, reachability analysis, component labeling). HPC-Coder's training data, while HPC-focused, may not adequately represent graph-specific parallel patterns, leading to oversimplified solutions that fail for sparse graph workloads.

4. *Framework idiom gaps:* OpenMP patterns like `#pragma omp critical` sections and lock-based synchronization appear inconsistently across attempts, and CUDA patterns like `__syncthreads()`, stream-based pipeline concurrency, and host-side batching are absent entirely. The model appears to have learned some idioms but not their consistent application.

=== Implications for Knowledge Graph Augmentation

These observations suggest that knowledge graph augmentation should specifically target:

- *Graph algorithm patterns:* Explicit retrieval of DFS/BFS templates, connected component algorithms, and traversal patterns
- *Synchronization correctness:* Retrieved examples showing when atomic operations suffice vs. when barriers or locks are necessary
- *Memory model semantics:* Documentation of GPU memory hierarchies, host-device communication, and the implications for algorithm design

The baseline results indicate that while HPC-Coder has foundational parallel programming knowledge, it lacks the domain specialization for graph workloads.

= Knowledge Graph Design and Construction

== Motivation and Design Philosophy

The baseline evaluation revealed that HPC-Coder's failures were not random but followed systematic patterns rooted in missing conceptual knowledge: incorrect traversal semantics, absence of synchronization primitives, and incomplete mental models of GPU memory hierarchies. This motivated the construction of a domain-specific knowledge graph that explicitly encodes the concepts the model was observed to lack, rather than relying on generic code retrieval.

The central design decision was to build the knowledge graph around a structured ontology rather than raw code snippets. An ontology-driven approach captures not just _what_ code looks like, but _why_ certain constructs are used, _when_ they are applicable, and _how_ they relate to one another. This relational structure is precisely what a parametric model at the 1.3B scale struggles to reconstruct from training data alone.

The ontology defines the following node types, each representing a distinct conceptual layer of HPC graph algorithm knowledge:

- *Algorithm* — the core computational problem (e.g. BFS)
- *AlgorithmVariant* — specific implementations or research variants of an algorithm, each with associated code
- *AlgorithmFunction* — the functional primitives used within an algorithm (e.g. `UPDATE`, `COND`)
- *DataStructure* — memory layout and representation choices (e.g. CSR, frontier queue)
- *Optimization* — performance techniques with explicit trigger conditions, overhead, and benefit
- *Abstraction* — framework-provided interfaces and primitives
- *Experiment*, *Dataset*, *Hardware* — empirical grounding for performance claims
- *Paper* — provenance and citation tracking

Relationships between nodes (such as `HAS_VARIANT`, `USES_STRUCTURE`, `APPLIES_TO`, `DEFINES`) make the graph traversable in ways that allow a retrieval system to follow conceptual chains: from an algorithm to its variants, from a variant to its required synchronization primitives, from a primitive to the memory model it assumes.

== Knowledge Graph Construction

The knowledge graph was constructed to cover the full set of algorithms represented in the benchmark evaluation suite, directly motivated by the failure modes observed in the baseline evaluation. The graph spans six algorithm domains — BFS traversal, Connected Components, Bellman-Ford shortest path, PageRank, Betweenness Centrality, and Graph Radii Estimation — each modelled at three levels of depth: algorithmic variants with annotated code, synchronization and optimization strategies, and memory model semantics.

=== Algorithm Coverage

Six `Algorithm` nodes form the top-level conceptual anchors of the graph, one per benchmark problem domain:

- *Breadth-First Search* — graph traversal exploring all vertices at current depth before advancing; O(V+E)
- *Connected Components* — identifies all connected components in an undirected graph; O(V+E)
- *Bellman-Ford* — single-source shortest paths supporting negative edge weights; O(V·E)
- *PageRank* — iterative rank propagation computing vertex importance scores; O(iterations·(V+E))
- *Betweenness Centrality* — centrality score based on shortest paths passing through each vertex; O(V·(V+E))
- *Graph Radii Estimation* — multi-source BFS propagation to estimate graph radius; O(V+E)

=== BFS Variants and Code Snippets

Eight distinct `AlgorithmVariant` nodes are connected to the BFS algorithm node, each carrying a `code_snippet` property with a self-contained, annotated implementation:

- *Serial BFS* — canonical FIFO queue implementation from Cormen et al. #cite(<Cormen_2022>), providing the correctness baseline
- *Top-Down BFS* — frontier-push traversal efficient for small frontiers using CSR adjacency
- *Bottom-Up BFS* — unvisited-vertex-pull traversal that avoids redundant edge checks for large frontiers
- *Direction-Optimizing BFS* — the Beamer et al. hybrid #cite(<6468458>) switching between top-down and bottom-up based on frontier edge ratio versus total edges
- *Parallel BFS with OpenMP* — shared-memory parallelisation using `#pragma omp parallel for` with CAS-based parent assignment
- *Parallel BFS with CUDA* — GPU-accelerated BFS using `atomicCAS` for concurrent frontier management #cite(<Harish_2007>)
- *Delta-Stepping BFS* (×2) — bucket-based generalisation supporting weighted graphs and SSSP

Each variant carries explicit `applicability_conditions` and `complexity` properties, enabling the retrieval system to select context based on graph characteristics and hardware target rather than returning a single fixed implementation.

=== Synchronization and Optimization Nodes

31 `Optimization` nodes encode the synchronization and traversal strategy knowledge that the baseline model was observed to lack. These cover: Compare-And-Swap (CAS) for lock-free concurrent parent assignment; level-barrier synchronization for correctness of level-synchronous BFS; mutex locks for high-contention updates; OpenMP implicit barriers; CUDA `__syncthreads()` for intra-block coordination; warp-level primitives (`__ballot_sync`, `__any_sync`); direction-switching logic (sparse top-down vs. dense bottom-up based on the $|E|/20$ threshold); CUDA memory transfer strategies (cudaMemcpy, pinned memory, Unified Memory); and coalesced global memory access patterns for CUDA BFS kernels.

Each node carries `trigger_condition`, `overhead`, and `benefit` properties, encoding the decision logic a programmer applies when choosing between strategies.

=== Memory Model and Data Structures

27 `DataStructure` nodes represent the memory hierarchy relevant to parallel graph execution, including: CSR (Compressed Sparse Row) with explicit `row_ptr`/`col_idx` layout description; Adjacency List for serial implementations; Frontier Queue (FIFO serial or parallel array); Visited/Parent Array with the `-1` sentinel convention; GPU Global Memory, GPU Shared Memory, GPU Registers, GPU Constant Memory, and CPU Host Memory — each with memory layout, capacity, and access pattern descriptions. The Ligra `VertexSubset` abstraction and its sparse/dense hybrid representation are also modelled.

=== Framework, Implementation, and Empirical Nodes

Six `Abstraction` nodes capture the Ligra framework interface: `EDGEMAP`, `EDGEMAPSPARSE`, `EDGEMAPDENSE`, `VERTEXMAP`, `VertexSubset`, and `SIZE`. Five `Implementation` nodes link algorithm variants to their Ligra source files (`apps/BFS.C`, `BC.C`, `PageRank.C`, `Components.C`, `BellmanFord.C`). Three `Dataset` nodes record benchmark graphs (RMAT 128M×2B, Twitter 41M×1.4B, Yahoo web 1.4B×6.6B), one `Hardware` node describes the 40-core Intel Nehalem evaluation platform, and four `Experiment` nodes record compiler flag configurations. Three `Paper` nodes provide provenance for CLRS, Beamer et al., and Harish & Narayanan.

== Graph Schema and Storage

#figure(
  image("schema.png", width: 100%),
  caption: [Schema of the HPC knowledge graph, showing relationships between algorithms, optimization strategies, and hardware-aware primitives.],
) <fig:schema>


The knowledge graph was stored in Neo4j, a native graph database, using Cypher for both schema definition and querying. The choice of a native graph database rather than a relational or document store was motivated by the need to perform efficient multi-hop traversal: a query for BFS synchronization context, for instance, traverses `Algorithm → AlgorithmVariant → Optimization → DataStructure` in a single path query, which would require multiple joins in a relational model.

The full knowledge graph as constructed contains the node counts summarised below.

#figure(
  table(
    columns: (2fr, 1fr),
    align: (left, center),
    [*Node Type*], [*Count*],
    [Optimization], [31],
    [DataStructure], [27],
    [AlgorithmFunction], [24],
    [AlgorithmVariant], [8],
    [Algorithm], [6],
    [Abstraction], [6],
    [Implementation], [5],
    [Experiment], [4],
    [Dataset], [3],
    [Paper], [3],
    [Framework], [1],
    [Hardware], [1],
    [*Total*], [*119*],
  ),
  caption: [Node composition of the knowledge graph.]
)

== Example Retrieval Paths

To illustrate how the graph structure supports context-aware retrieval, consider the following example Cypher queries and the context they surface:

*Retrieving all BFS variants with their code and applicable synchronization:*
```
MATCH (bfs:Algorithm {name: "Breadth-First Search"})
      -[:HAS_VARIANT]->(v:AlgorithmVariant)
      -[:APPLIES_TO]-(o:Optimization)
RETURN v.variant_name, v.code_snippet, o.description, o.trigger_condition
```

*Retrieving memory structures required by CUDA BFS:*
```
MATCH (v:AlgorithmVariant {variant_name: "Parallel BFS with CUDA"})
      -[:USES_STRUCTURE]->(ds:DataStructure)
RETURN ds.format, ds.memory_layout, ds.representation_type
```

*Retrieving the full synchronization decision context:*
```
MATCH (o:Optimization)-[:APPLIES_TO]->(v:AlgorithmVariant)
      -[:HAS_VARIANT]-(bfs:Algorithm {name: "Breadth-First Search"})
RETURN o.description, o.trigger_condition, o.overhead,
       o.benefit, v.variant_name
```

These queries demonstrate that the graph can surface not just code but the surrounding decision context — when to use a construct, what it costs, and what it buys — which is the level of specificity required to correct the failure modes observed in the baseline evaluation.

= Methodology

#figure(
  image("GraphRAG-Coder.png", width: 90%),
  caption: [Overview of the GraphRAG-Coder architecture showing hybrid semantic-structural retrieval, multi-hop subgraph expansion, flow-based pruning, reliability reranking, and iterative SLM-based HPC code generation (high-resolution version available #link("https://drive.google.com/file/d/19FRR8OFFdbwtknYL2Atm-Bydj7nJcvO5/view?usp=sharing")[here]).],
  placement: top,
  scope: "parent",
) <fig:pipeline>

== Experimental Setup
To ensure reproducibility, we specify the hardware and software configuration used for all experiments. The generation and embedding workloads were executed on a workstation equipped with an AMD Ryzen 7 6800HS CPU (8 cores, 16 threads) and an NVIDIA RTX 3060 GPU (12GB VRAM). Inference was performed using the Hugging Face `transformers` (v5.3.0) library with a PyTorch (v2.5.1) backend. For code generation, we employed a temperature of $0.3$ and $top_p = 0.95$ with sampling enabled, constrained by a maximum context window of $4096$ tokens. Semantic retrieval utilized the `BAAI/bge-small-en-v1.5` embedding model (384 dimensions). The knowledge graph was managed using Neo4j version 5.14. Initial retrieval utilized a $top-k$ value of $5$ for both vector and structural search paradigms prior to pruning and reranking. Our implementation of GraphRAG-Coder is available at #link("https://github.com/dishap22/GraphRAG-Coder")[github.com/dishap22/GraphRAG-Coder]. The repository is currently private; access can be shared upon request for review purposes.

To address the insufficiency of parametric knowledge for specialized HPC optimizations #cite(<Athale_2025>), we implement a multi-stage GraphRAG retrieval pipeline (illustrated in @fig:pipeline) to ensure HPC domain knowledge is explicitly available to the LLM. 

== Retrieval Pipeline Architecture
The retrieval architecture is designed to provide algorithmically relevant context while mitigating the "context overload" typical of traditional RAG systems #cite(<chen2025pathragpruninggraphbasedretrieval>). The pipeline follows a three-stage process:
1. *Hybrid Multi-Modal Retrieval*: Identifies initial "seed" nodes using a combination of dense vector embeddings and structural Cypher queries.
2. *Flow-Based Subgraph Pruning*: Expands the search neighborhood from seed nodes and applies a propagation-based pruning algorithm to identify the most influential relational paths.
3. *Reliability-Driven Reranking*: Calibrates the final context window by scoring nodes based on topological soundness and structural grounding, ensuring the most reliable evidence is prioritized at the context boundaries.

== Hybrid Semantic-Structural Retrieval
Following the principle that different search paradigms exhibit complementary strengths #cite(<Athale_2025>), we implement a hybrid strategy that combines the broad conceptual discovery of vector search with the high-precision identifier matching of structural queries.

The system generates a unified scoring function for each node $n$:
$ S(n) = w_"vec" dot S_"vec"(n) + w_"str" dot S_"str"(n) $
where $w_"vec" = 0.75$ and $w_"str" = 0.25$ balance semantic and structural signals. The semantic component utilizes dense vector embeddings to capture developer intent and handle synonymous constructs, while the structural component leverages Cypher-based heuristic search to identify exact parallel programming identifiers (e.g., OpenMP pragmas, CUDA intrinsics) within the Neo4j knowledge graph.

== Flow-Based Context Pruning
To manage the strict context window constraints of SLMs, we implement a flow-based pruning module inspired by the PathRAG framework #cite(<chen2025pathragpruninggraphbasedretrieval>). Naive retrieval often introduces noise that degrades code generation accuracy; research indicates that path-centric pruning can reduce token consumption while improving logical coherence #cite(<chen2025pathragpruninggraphbasedretrieval>).

The flow-based pruning module treats the knowledge graph as a diffusion system, utilizing a Personalized PageRank (PPR) formulation #cite(<334>) to propagate a "resource" score from the initial seed nodes ($R_0$) across the relational neighborhood. The resource vector at iteration $k+1$ is calculated as:
$ R_{k+1} = alpha dot W dot R_k + (1 - alpha) dot R_0 $
where $alpha=0.85$ is the damping factor, and $W$ is the row-normalized transition matrix. The matrix $W$ is weighted by relationship importance (e.g., `CITES`, `USES_STRUCTURE`, `APPLIES_TO`), ensuring that resource flow follows the most critical architectural dependencies. Nodes whose final scores fall below a threshold (set to $0.01$) are pruned, resulting in a high-density subgraph that preserves the logical backbone of the HPC algorithm while discarding irrelevant entities.

== Reliability-Based Reranking
The final stage of the pipeline employs a reliability-based reranker to order the pruned nodes for consumption by the SLM. This module prioritizes structural reliability over simple semantic similarity, ensuring that retrieved subgraphs are topologically sound and grounded in the query's original intent.

The reranker utilizes a unified scoring formula that leverages propagation metadata:
$ S_"rerank" = (w_"prop" dot P + w_"ground" dot G + w_"div" dot D + w_"pred" dot P_d) / (1 + w_"red" dot R) $
The scoring components are defined as:
- *Propagation (P)*: The normalized PPR-based relevance score from the diffusion phase.
- *Grounding (G)*: The structural grounding score, measured by the percentage of initial seeds contributing to the node.
- *Diversity (D)*: The path count and relational variety score.
- *Predecessor Diversity ($P_d$)*: The number of distinct incoming paths, identifying critical structural nodes.
- *Redundancy (R)*: A penalty factor for overlapping information based on label and property similarity.

To mitigate the "lost-in-the-middle" phenomenon, where models fail to synthesize information placed in the center of long contexts #cite(<liu2023lostmiddlelanguagemodels>),
the reranker applies a bidirectional interleaving reordering. This strategy places the highest-scoring nodes at the beginning and end of the prompt context, aligning with the primary attention regions of Transformer-based models.


= Results and Ablations

We evaluate our GraphRAG-Coder pipeline on parallel graph kernels derived from the ParEval benchmark suite #cite(<Nichols_2024>). We distinguish between: (i) *Pass\@1 correctness* (successful first attempt), and (ii) *eventual solvability* within the 5-attempt retry budget.

== Keyword-Based Semantic Retrieval

As a first step toward full knowledge-graph-augmented generation, we evaluated a retrieval strategy that queries the Neo4j knowledge graph directly using structured Cypher traversals, without any dense embedding or vector-similarity search. Context is injected into the prompt by traversing from the target algorithm node through its variant, synchronization, and data-structure neighbours. This approach tests whether the relational structure of the graph alone — independent of semantic similarity scoring — is sufficient to improve generation quality.

=== Quantitative Results

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.60],
    [1.0],
    [
      count_components — Success (1 cycle) \
      edge_count — Success (1 cycle) \
      highest_degree — Success (1 cycle) \
      largest_component — Compile Error \
      shortest_path — Compile Error
    ],

    [CUDA],
    [0.20],
    [—],
    [
      edge_count — Success (1 cycle) \
      largest_component — Success (4 cycles, Pass\@1 = 0) \
      count_components — Compile Error \
      highest_degree — Validation Error \
      shortest_path — Validation Error
    ],
  ),
  caption: [Performance of HPC-Coder augmented with keyword-based semantic retrieval on OpenMP and CUDA graph workloads.]
)

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Problem*], [*Baseline OMP*], [*RAG OMP*], [*Baseline CUDA*], [*RAG CUDA*],

    [count_components], [Validation Error], [*Success*], [Compile Error], [Compile Error],
    [edge_count],       [*Success*],        [*Success*], [Compile Error], [*Success*],
    [highest_degree],   [Validation Error], [*Success*], [Compile Error], [Validation Error],
    [largest_component],[Validation Error], [Compile Error], [Compile Error], [*Success*],
    [shortest_path],    [Compile Error],    [Compile Error], [Compile Error], [Validation Error],
  ),
  caption: [Per-problem comparison of baseline vs. keyword-based semantic retrieval outcomes.]
)

#figure(
  table(
    columns: (2fr, 1fr, 1fr),
    align: (left, center, center),

    [*Metric*], [*Baseline*], [*Keyword-Based Semantic Retrieval*],

    [OpenMP Pass\@1],           [0.20], [*0.60*],
    [CUDA Pass\@1],             [0.00], [*0.20*],
    [Combined Pass\@1],         [0.10], [*0.40*],
    [OpenMP Mean Cycles],       [2.7],  [*1.0*],
    [CUDA Compile Errors],      [5/5],  [1/5],
    [CUDA Validation Errors],   [0/5],  [2/5],
  ),
  caption: [Aggregate metrics comparing baseline and keyword-based semantic retrieval performance.]
)

=== Analysis

*What improved.* The structured retrieval context produced substantial gains across both frameworks. OpenMP Pass\@1 tripled from 0.20 to 0.60, and all three successes were achieved on the first generation attempt — indicating that the injected BFS variant and synchronization context was sufficient to correct the race conditions and memory indexing errors that often required multiple self-correction cycles in the baseline. In CUDA, compile errors dropped from 5/5 to 1/5, and one problem (`edge_count`) succeeded on the first attempt, bringing CUDA Pass\@1 from 0.00 to 0.20. The knowledge graph context appears to have given the model the scaffolding it needed for host-device memory management and kernel launch syntax, which were the dominant compile-time failure modes in the baseline.

Notably, `largest_component` in CUDA eventually succeeded after 4 cycles, but does not count toward Pass\@1. It does demonstrate that for more complex graph algorithms, iterative self-correction can recover correctness even when the first attempt fails, and the retrieval context at least produces compilable, runnable kernels.

*What did not improve.* `shortest_path` remained unsolved in both frameworks despite the knowledge graph containing a Bellman-Ford node. In OpenMP it continued to produce compile errors, and in CUDA it progressed from a compile error to a validation error — the kernel now compiles and runs but produces an incorrect result. This suggests the retrieved Bellman-Ford context was not sufficient to guide the model toward a correct iterative relaxation implementation; the model may be retrieving the node but failing to translate the multi-pass convergence semantics into a correct parallel loop structure.

`count_components` in CUDA also continued to fail at compile time, despite Connected Components being present in the knowledge graph. This points to a retrieval or context-injection issue rather than a gap in graph coverage — the relevant node exists but its context is apparently not surfacing the multi-kernel coordination patterns required for a correct CUDA implementation.

`highest_degree` in CUDA moved from a compile error to a validation error. The kernel now compiles and runs, which is a meaningful structural improvement, but the result is incorrect. The knowledge graph does not currently model degree-computation or reduction patterns explicitly, which likely explains the remaining gap.

== Hybrid Syntactic + Semantic Retrieval

The hybrid encoding approach combines keyword-based semantic retrieval with dense vector embeddings, augmenting the structured Cypher context with semantically similar code snippets retrieved via embedding similarity. This addresses a limitation of pure graph traversal — that relevant context may exist in the graph but not be reachable through fixed relationship paths — by allowing fuzzy matching over node properties and code snippets.

=== Quantitative Results

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.60],
    [1.0],
    [
      count_components — Success (1 cycle) \
      edge_count — Success (1 cycle) \
      highest_degree — Success (1 cycle) \
      shortest_path — Success (4 cycles, Pass\@1 = 0) \
      largest_component — Compile Error
    ],

    [CUDA],
    [0.20],
    [—],
    [
      shortest_path — Success (1 cycle) \
      edge_count — Success (2 cycles, Pass\@1 = 0) \
      largest_component — Success (4 cycles, Pass\@1 = 0) \
      count_components — Validation Error \
      highest_degree — Validation Error
    ],
  ),
  caption: [Performance of HPC-Coder augmented with hybrid syntactic + semantic retrieval on OpenMP and CUDA graph workloads.]
)

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Problem*], [*Graph-Trav. OMP*], [*Hybrid OMP*], [*Graph-Trav. CUDA*], [*Hybrid CUDA*],

    [count_components], [*Success*],     [*Success*],        [Compile Error],    [Validation Error],
    [edge_count],       [*Success*],     [*Success*],        [*Success*],        [*Success* (2 cyc.)],
    [highest_degree],   [*Success*],     [*Success*],        [Validation Error], [Validation Error],
    [largest_component],[Compile Error], [Compile Error],    [*Success* (4 cyc.)], [*Success* (4 cyc.)],
    [shortest_path],    [Compile Error], [*Success* (4 cyc.)], [Validation Error], [*Success*],
  ),
  caption: [Per-problem comparison of keyword-based semantic retrieval vs. hybrid syntactic + semantic retrieval. Bold denotes Pass\@1 = 1.]
)

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),

    [*Metric*], [*Baseline*], [*Graph-Trav. RAG*], [*Hybrid RAG*],

    [OpenMP Pass\@1],         [0.20], [0.60], [*0.60*],
    [CUDA Pass\@1],           [0.00], [0.20], [*0.20*],
    [Combined Pass\@1],       [0.10], [0.40], [*0.40*],
    [OpenMP Compile Errors],  [1/5],  [2/5],  [1/5],
    [CUDA Compile Errors],    [5/5],  [1/5],  [0/5],
    [CUDA Validation Errors], [0/5],  [2/5],  [2/5],
  ),
  caption: [Aggregate metrics across all three configurations.]
)

=== Analysis

*What improved.* The most notable gain from hybrid encoding is the resolution of `shortest_path` in CUDA, which now succeeds on the first attempt (Pass\@1 = 1). This is the only problem that failed under keyword-based semantic retrieval despite a relevant algorithm node (Bellman-Ford) being present in the graph — suggesting that embedding-based retrieval was able to surface more actionable implementation context that pure Cypher traversal missed. In OpenMP, `shortest_path` also eventually succeeded (cycle 4), though not within Pass\@1. Across CUDA, compile errors dropped to 0/5, meaning every generated kernel now at least compiles and executes — a meaningful structural improvement over both the baseline and keyword-based semantic retrieval.

*What did not improve.* Pass\@1 scores are unchanged from the keyword-based semantic retrieval run (OpenMP 0.60, CUDA 0.20, combined 0.40), indicating that hybrid encoding did not push any additional problems into first-attempt correctness. In CUDA, `count_components` regressed from a compile error to a validation error — the kernel now runs but produces wrong results. While this reflects the same compile-error-to-validation-error progression seen in earlier iterations, it also means connected-component detection has not been solved correctly in CUDA across any configuration. `highest_degree` in CUDA remains a persistent validation error across all three runs, consistent with the absence of explicit degree-reduction patterns in the knowledge graph regardless of retrieval strategy.

`edge_count` in CUDA, previously a Pass\@1 success under keyword-based semantic retrieval, now requires 2 cycles — a minor regression, though it still ultimately succeeds.

== Hybrid Retrieval + PathRAG-Inspired Pruning

This configuration extends hybrid encoding with a flow-based graph pruning step applied after retrieval. Rather than injecting all retrieved nodes into the prompt, the pruner scores and filters them using iterative resource propagation, retaining only nodes above a relevance threshold. The goal is to reduce prompt noise from tangentially related context that may have been retrieved by the embedding search but is not structurally close to the query.

=== Quantitative Results

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.20],
    [1.0],
    [
      count_components --- Success (1 cycle) \
      edge_count --- Success (4 cycles, Pass\@1 = 0) \
      highest_degree --- Success (2 cycles, Pass\@1 = 0) \
      largest_component --- Success (5 cycles, Pass\@1 = 0) \
      shortest_path --- Success (5 cycles, Pass\@1 = 0)
    ],

    [CUDA],
    [0.20],
    [—],
    [
      edge_count --- Success (1 cycle) \
      highest_degree --- Success (2 cycles, Pass\@1 = 0) \
      shortest_path --- Success (3 cycles, Pass\@1 = 0) \
      count_components --- Validation Error \
      largest_component --- Validation Error
    ],
  ),
  caption: [Performance of HPC-Coder augmented with hybrid retrieval and PathRAG-Inspired pruning.]
)

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Problem*], [*Hybrid OMP*], [*Pruning OMP*], [*Hybrid CUDA*], [*Pruning CUDA*],

    [count_components], [*Success*],        [*Success*],        [Validation Error], [Validation Error],
    [edge_count],       [*Success*],        [*Success* (4 cyc.)], [*Success* (2 cyc.)], [*Success*],
    [highest_degree],   [*Success*],        [*Success* (2 cyc.)], [Validation Error], [*Success* (2 cyc.)],
    [largest_component],[Compile Error],    [*Success* (5 cyc.)], [*Success* (4 cyc.)], [Validation Error],
    [shortest_path],    [*Success* (4 cyc.)], [*Success* (5 cyc.)], [*Success*],        [*Success* (3 cyc.)],
  ),
  caption: [Per-problem comparison of hybrid retrieval vs. hybrid retrieval + pruning. Bold denotes Pass\@1 = 1.]
)

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Metric*], [*Baseline*], [*Graph-Trav.*], [*Hybrid*], [*Hybrid + Pruning*],

    [OpenMP Pass\@1],         [0.20], [0.60], [0.60], [*0.20*],
    [CUDA Pass\@1],           [0.00], [0.20], [0.20], [*0.20*],
    [Combined Pass\@1],       [0.10], [0.40], [0.40], [*0.20*],
    [OpenMP Eventually Solved],  [3/5],  [3/5],  [4/5],  [5/5],
    [CUDA Eventually Solved],    [0/5],  [2/5],  [3/5],  [3/5],
    [CUDA Compile Errors],     [5/5],  [1/5],  [0/5],  [0/5],
    [CUDA Validation Errors],  [0/5],  [2/5],  [2/5],  [2/5],
  ),
  caption: [Aggregate metrics across all configurations. "Eventually Solved" counts any eventual success regardless of cycle count.]
)

=== Analysis

*What improved.* The most significant gain from adding the pruning step is breadth of eventual solvability. In OpenMP, all 5 problems now succeed within the retry budget — the first time any configuration achieves full problem coverage in either framework, even if most require multiple cycles. `largest_component` in OpenMP, which had produced a compile error in every prior configuration, now succeeds at cycle 5. In CUDA, `highest_degree` finally produces a correct result (cycle 2), resolving a persistent validation error that survived across all previous RAG runs. CUDA compile errors remain at 0/5, consistent with hybrid encoding.

*What did not improve.* Pass\@1 scores drop significantly relative to hybrid encoding — from 0.60 to 0.20 in OpenMP and from 0.20 to 0.20 in CUDA (combined 0.40 → 0.20). The pruning step appears to be removing context that was helpful for first-attempt generation, causing the model to require more self-correction cycles. `edge_count` in OpenMP is the clearest example: it was a Pass\@1 success in all prior configurations but now requires 4 cycles. This suggests the pruner's threshold is discarding nodes that, while not highest-ranked by PPR score, were directly relevant to simpler problems.

`count_components` and `largest_component` in CUDA regressed from eventual successes (under hybrid encoding) to persistent validation errors, representing the sharpest negative result of this configuration. The pruner may be discarding the connected-components traversal context that allowed those kernels to converge given enough retries.

== Hybrid Retrieval + Reliability Reranking

This configuration applies reliability-based reranking directly on top of hybrid retrieval, without the intermediate PPR pruning step. The reranker scores all retrieved nodes using a composite formula incorporating propagation score, structural grounding, path diversity, predecessor count, and a redundancy penalty. Nodes are then interleaved bidirectionally in the prompt — highest-scoring at the start and end, lower-scoring in the middle — to counteract the "lost-in-the-middle" degradation observed in Transformer attention over long contexts. This isolates the effect of reranking alone, separate from pruning.

=== Quantitative Results

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.20],
    [1.0],
    [
      highest_degree --- Success (1 cycle) \
      count_components --- Success (3 cycles, Pass\@1 = 0) \
      largest_component --- Success (5 cycles, Pass\@1 = 0) \
      shortest_path --- Success (4 cycles, Pass\@1 = 0) \
      edge_count --- Success (5 cycles, Pass\@1 = 0)
    ],

    [CUDA],
    [0.20],
    [---],
    [
      edge_count --- Success (1 cycle) \
      largest_component --- Success (2 cycles, Pass\@1 = 0) \
      count_components --- Validation Error \
      highest_degree --- Validation Error \
      shortest_path --- Compile Error
    ],
  ),
  caption: [Performance of HPC-Coder augmented with hybrid retrieval and reliability reranking on OpenMP and CUDA graph workloads.]
)

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Problem*], [*Hybrid OMP*], [*Rerank OMP*], [*Hybrid CUDA*], [*Rerank CUDA*],

    [count_components], [*Success*],        [*Success* (3 cyc.)],  [Validation Error], [Validation Error],
    [edge_count],       [*Success*],        [*Success* (5 cyc.)],  [*Success* (2 cyc.)], [*Success*],
    [highest_degree],   [*Success*],        [*Success*],         [Validation Error], [Validation Error],
    [largest_component],[Compile Error],    [*Success* (5 cyc.)],  [*Success* (4 cyc.)], [*Success* (2 cyc.)],
    [shortest_path],    [*Success* (4 cyc.)], [*Success* (4 cyc.)],  [*Success*],        [Compile Error],
  ),
  caption: [Per-problem comparison of hybrid retrieval vs. hybrid retrieval + reranking. Bold denotes Pass\@1 = 1.]
)

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Metric*], [*Baseline*], [*Keyword*], [*Hybrid*], [*Hybrid + Rerank*],

    [OpenMP Pass\@1],        [0.20], [0.60], [0.60], [*0.20*],
    [CUDA Pass\@1],          [0.00], [0.20], [0.20], [*0.20*],
    [Combined Pass\@1],      [0.10], [0.40], [0.40], [*0.20*],
    [OpenMP Eventually Solved],          [3/5],  [3/5],  [4/5],  [5/5],
    [CUDA Eventually Solved],            [0/5],  [2/5],  [3/5],  [2/5],
    [CUDA Compile Errors],    [5/5],  [1/5],  [0/5],  [1/5],
    [CUDA Validation Errors], [0/5],  [2/5],  [2/5],  [2/5],
  ),
  caption: [Full aggregate comparison across all pipeline configurations. "Eventually Solved" counts any eventual success within the retry budget.]
)

=== Analysis

*What improved.* OpenMP achieves full eventual coverage (5/5 solved within the retry budget), the same breadth as hybrid + pruning but reached here without the pruning step — suggesting the reranker alone is sufficient to unlock some of the harder problems. `largest_component` in CUDA succeeds at cycle 2, an improvement over the 4-cycle result under hybrid retrieval alone. `edge_count` in CUDA recovers its Pass\@1 = 1 result after losing it in the hybrid-only run.

*What did not improve.* Pass\@1 drops from 0.60 to 0.20 in OpenMP relative to hybrid retrieval, mirroring the same regression seen when pruning was added. The reranker is clearly disrupting first-attempt generation for problems that hybrid retrieval alone solved reliably — `edge_count`, `count_components`, and `highest_degree` in OpenMP all slip to multi-cycle successes. `shortest_path` in CUDA is the sharpest regression: it was a Pass\@1 = 1 success under hybrid retrieval but now fails to compile entirely — worse than the baseline for that problem. This suggests the bidirectional interleaving is displacing the Bellman-Ford implementation context out of the model's primary attention regions.

`highest_degree` in CUDA also regresses from a 2-cycle success (hybrid) back to a persistent validation error, and `count_components` remains unsolved in CUDA across all configurations.

== Full Pipeline: Hybrid Retrieval + Pruning + Reliability Reranking

The full GraphRAG-Coder pipeline combines all three post-retrieval stages: hybrid semantic-structural retrieval, PPR-based flow pruning, and reliability-driven reranking with bidirectional interleaving. This configuration tests whether the pruning and reranking stages interact constructively — with pruning reducing noise before reranking orders the survivors — or whether their combined effect compounds the individual regressions observed in the ablations above.

=== Quantitative Results

#figure(
  table(
    columns: (1.1fr, 0.9fr, 1.2fr, 3.5fr),
    align: (center, center, center, left),

    [Framework],
    [Pass\@1],
    [Mean Cycles to Success],
    [Problem-wise Results],

    [OpenMP],
    [0.20],
    [1.0],
    [
      count_components --- Success (1 cycle) \
      edge_count --- Success (3 cycles, Pass\@1 = 0) \
      highest_degree --- Success (2 cycles, Pass\@1 = 0) \
      largest_component --- Success (2 cycles, Pass\@1 = 0) \
      shortest_path --- Success (3 cycles, Pass\@1 = 0)
    ],

    [CUDA],
    [0.40],
    [---],
    [
      edge_count --- Success (1 cycle) \
      largest_component --- Success (1 cycle) \
      count_components --- Validation Error \
      highest_degree --- Validation Error \
      shortest_path --- Compile Error
    ],
  ),
  caption: [Performance of the full GraphRAG-Coder pipeline (hybrid retrieval + pruning + reranking) on OpenMP and CUDA graph workloads.]
)

#figure(
  table(
    columns: (1.3fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),

    [*Problem*], [*Pruning OMP*], [*Full OMP*], [*Pruning CUDA*], [*Full CUDA*],

    [count_components], [*Success*],        [*Success*],        [Validation Error], [Validation Error],
    [edge_count],       [*Success* (4 cyc.)], [*Success* (3 cyc.)], [*Success*],        [*Success*],
    [highest_degree],   [*Success* (2 cyc.)], [*Success* (2 cyc.)], [*Success* (2 cyc.)], [Validation Error],
    [largest_component],[*Success* (5 cyc.)], [*Success* (2 cyc.)], [Validation Error], [*Success*],
    [shortest_path],    [*Success* (5 cyc.)], [*Success* (3 cyc.)], [*Success* (3 cyc.)], [Compile Error],
  ),
  caption: [Per-problem comparison of hybrid + pruning vs. full pipeline. Bold denotes Pass\@1 = 1.]
)

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center, center),

    [*Metric*], [*Baseline*], [*Keyword*], [*Hybrid*], [*+ Pruning*], [*+ Rerank*], [*Full*],

    [OpenMP Pass\@1],        [0.20], [0.60], [0.60], [0.20], [0.20], [*0.20*],
    [CUDA Pass\@1],          [0.00], [0.20], [0.20], [0.20], [0.20], [*0.40*],
    [Combined Pass\@1],      [0.10], [0.40], [0.40], [0.20], [0.20], [*0.30*],
    [OpenMP Eventually Solved],          [3/5],  [3/5],  [4/5],  [5/5],  [5/5],  [5/5],
    [CUDA Eventually Solved],            [0/5],  [2/5],  [3/5],  [3/5],  [2/5],  [2/5],
    [CUDA Compile Errors],    [5/5],  [1/5],  [0/5],  [0/5],  [1/5],  [1/5],
    [CUDA Validation Errors], [0/5],  [2/5],  [2/5],  [2/5],  [2/5],  [2/5],
  ),
  caption: [Full aggregate comparison across all pipeline configurations. "Eventually Solved" counts any eventual success within the retry budget.]
)

=== Analysis

*What improved.* The full pipeline delivers the best CUDA Pass\@1 of any configuration at 0.40, with both `edge_count` and `largest_component` succeeding on the first attempt. `largest_component` in particular had never achieved Pass\@1 in any prior configuration — it required 4 cycles under hybrid retrieval and failed outright under pruning alone — making this the standout result of the full pipeline. In OpenMP, the cycle counts for harder problems improve relative to pruning-only: `largest_component` drops from 5 cycles to 2, and `shortest_path` from 5 to 3, suggesting the reranker is helping place the most relevant context more effectively when the pruner has already removed noise.

*What did not improve.* OpenMP Pass\@1 remains at 0.20, with `count_components` the only first-attempt success — a regression from the 0.60 achieved by keyword-based and hybrid retrieval alone. `shortest_path` in CUDA continues to compile-error, consistent with the reranking-only run and suggesting this regression is attributable specifically to the reranker displacing Bellman-Ford context, not the pruner. `count_components` and `highest_degree` in CUDA remain persistent validation errors across every configuration in the ablation.

= Model Comparison and Resource Analysis

To contextualize the performance of GraphRAG-Coder, we perform a head-to-head comparison against the Gemini 3 Flash frontier model. This comparison evaluates not only generation accuracy (Pass\@1) but also the operational trade-offs including latency, token consumption, model scale, and cost.

#figure(
  table(
    columns: (2fr, 1.5fr, 1.5fr),
    align: (left, center, center),
    [*Metric*], [*GraphRAG-Coder*], [*Gemini 3 Flash*],
    [Framework Target], [HPC-Coder-1.3B], [Frontier (Flash)],
    [OpenMP Pass\@1], [20%], [100%],
    [OpenMP Eventual Success], [100%], [100%],
    [CUDA Pass\@1], [40%], [80%],
    [CUDA Eventual Success], [40%], [100%],
    [Avg. Latency (OpenMP)], [13.46s], [227.62s],
    [Avg. Latency (CUDA)], [19.36s], [206.25s],
    [Avg. Input Tokens], [315], [255],
    [Avg. Output Tokens], [408], [378],
    [Parameters], [1.3B], [Undisclosed (public estimates say order of trillions)],
    [Operational Cost], [Free (Local)], [\$0.50 / \$3.00 (per 1M)],
    [Deployment Mode], [On-prem/Edge], [API-only],
  ),
  caption: [Comparative analysis of GraphRAG-Coder (local SLM) vs. Gemini 3 Flash (frontier API). Performance data for GraphRAG-Coder is based on the full pipeline configuration.],
)

The results highlight the primary value proposition of the GraphRAG-Coder framework. While Gemini 3 Flash achieves higher first-attempt accuracy (Pass\@1), GraphRAG-Coder achieves **parity in eventual solvability** for OpenMP workloads (100%) within the retry budget. Furthermore, it delivers this performance with significantly lower latency — averaging under 20 seconds per kernel generation compared to over 200 seconds for the frontier model in our evaluation environment via the API. This ~10x latency advantage, combined with zero per-token operational costs and the ability to run entirely on-premise, makes the GraphRAG-SLM approach highly suitable for high-frequency optimization loops and sensitive HPC environments where external API dependencies are prohibited.

The slightly higher input token count for GraphRAG-Coder (315 vs 255) is attributable to the injection of structured knowledge graph context; however, this overhead is negligible compared to the inference speedup gained by using a 1.3B parameter model.

Google has not officially disclosed the parameter count of Gemini 3. However, public estimates and community speculation suggest that the model may operate at a substantially larger scale (reportedly on the order of trillions of parameters). While these figures are unverified, they provide qualitative context for comparing the computational scale of frontier proprietary models against the 1.3B-parameter HPC-Coder model used in this work.

= Conclusion
This work has demonstrated the effectiveness of augmenting Small Language Models (SLMs) with a domain-specific knowledge graph for high-performance computing code generation tasks. Starting from a 1.3B parameter HPC-specialized model that achieved a combined Pass\@1 of 0.10 on parallel graph kernel generation — with CUDA kernels failing to compile entirely — we showed that structured external knowledge can substantially close the parametric gap without increasing model size or inference cost.

The ablation across four retrieval configurations reveals a consistent pattern: keyword-based and hybrid semantic-structural retrieval deliver the strongest OpenMP first-attempt reliability, improving OpenMP Pass\@1 from 0.20 to 0.60. The addition of flow-based pruning and reliability reranking trades some of this first-attempt reliability for broader eventual coverage; however, the full pipeline achieves the best CUDA Pass\@1 of any configuration (0.40) — with `largest_component` achieving a first-attempt success that no simpler retrieval strategy could produce.

Two problems — `count_components` and `highest_degree` in CUDA — remained unsolved as validation errors across every configuration, pointing to a limitation that retrieval strategy alone cannot address: the knowledge graph's current BFS-centric subgraph does not model parallel reduction semantics or connected-component labelling with sufficient implementation depth for the model to generate correct CUDA kernels. This is a knowledge graph construction problem, not a retrieval problem, and represents the clearest direction for future work.

More broadly, this work suggests that the architectural choice of where to inject domain knowledge — through retrieval strategy, context pruning, or prompt ordering — has a significant and problem-dependent effect on generation quality. No single pipeline configuration dominated across all problems and frameworks, indicating that adaptive retrieval strategies, where the pipeline configuration is selected based on query characteristics, may be a promising direction. The knowledge graph ontology itself, with its explicit encoding of synchronization mechanisms, memory hierarchies, and algorithm variants, proved to be a more robust foundation for code generation than parametric knowledge alone, even at the 1.3B scale.

= Limitations and Future Work

While our results are promising, several limitations remain that provide avenues for future research:

- *Model Diversity and Scaling*: This study focused primarily on a 1.3B parameter HPC-specialized model. Future work should evaluate the impact of the GraphRAG pipeline across a broader spectrum of model sizes and architectures to determine the scaling laws of structural retrieval augmentation.
- *Quantitative Resource Analysis*: The comparison of latency, throughput, and token costs must be extended to multi-agent LLM systems to fully quantify the efficiency gains of the GraphRAG-SLM approach.
- *Knowledge Graph Expansion*: The current knowledge graph is primarily focused on BFS and its variants. Expanding the ontology to include more diverse HPC algorithms, complex data structures, and specific hardware optimizations (e.g., FPGA or specialized accelerators) is critical for broader applicability.
- *Retrieval Hyperparameter Optimization*: We employed heuristic weights and thresholds for the hybrid strategy and pruner. An exhaustive parameter sweep or an automated tuning mechanism could further optimize retrieval precision and context density.
- *Agentic Feedback Loops*: Integrating the retrieval pipeline with a full agentic loop—including reflection agents, performance counter feedback, and diagnostic error traces—could further enhance the model's self-correction capabilities, building upon the multi-agent frameworks from last semester's work.
- *Dynamic Ontology Evolution*: Implementing a requerying mechanism for the agent to identify and fill knowledge gaps, combined with an autonomous ontology update system, would allow the knowledge graph to co-evolve with the codebase and automatically adapt to new parallel programming paradigms.

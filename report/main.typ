#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [GraphRAG-Coder: Knowledge Graph Augmented SLMs for High Performance Graph Kernels],
  abstract: [
    The process of scientific writing is often tangled up with the intricacies of typesetting, leading to frustration and wasted time for researchers. In this paper, we introduce Typst, a new typesetting system designed specifically for scientific writing. Typst untangles the typesetting process, allowing researchers to compose papers faster. In a series of experiments we demonstrate that Typst offers several advantages, including faster document creation, simplified syntax, and increased ease-of-use.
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
  ),
  index-terms: ("High-Performance Computing", "Graphs", "Knowledge Graphs", "SLMs"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction
Recent advances in Large Language Models (LLMs) have demonstrated strong capabilities in automated code generation, optimization, and scientific programming tasks. In the domain of High Performance Computing (HPC), researchers have increasingly explored agentic workflows, wherein an LLM iteratively generates, evaluates and refines code, using compiler feedback, correctness tests, and performance metrics. Our previous semester's  work followed this paradigm.

This approach demonstrated that LLMs can successfully discover optimisation strategies, including cache-aware tiling, vectorisation, loop unrolling, data packing, and Fused Multiply-Add (FMA) optimizations. However, the work also exposed an important limitations of current LLM-centric systems.

Agentic LLM pipelines are computationally expensive. They require repeated inference calls, long contexts with historical iterations, and substantial hardware resources for both generation and evaluation. These costs become especially significant in HPC workflows, where optimisation often requires many cycles of refinement. Maintaining iterative histories, roofline analyses, cache statistics, and evaluation feedback further increases both latency and memory requirements.

These limitations motivate the exploration of Small Language Models (SLMs) as an alternative for HPC code generation tasks. Compared to large frontier models, SLMs offer lower inference cot, reduced memory consumption, faster execution, and improved deployability in resource-constrained environments. However, their smaller parameter capacity makes to challenging to encode extensive domain-specific knowledge internally, particularly for specialised HPC optimisation techniques and parallel programming patterns.

To address this challenge, this work explores a Retrieval-Augmented Generation (RAG) framework, built around a domain-specific knowledge graph for HPC code generation. Instead of relying solely on parametric knowledge, the proposed system retrieves relevant performance-related insights from a structured knowledge graph, and injects this information into the generation pipeline.

Unlike prior knowledge-graph approaches that primariy focus on repository structure or software dependency relationships, our design focuses on capturing HPC-specific optimisation knowledge, and the relationships between graph properties, performance bottlenecks, hardware-aware optimisation strategies, and implementation techniques. In particular, this work focuses on graph-based parallel workloads, where memory access patterns, synchronization behaviour, workload balancing, and frontier management significantly influence performance.

The primary goal of this research is to investigate whether augmenting a 1.5B parameter HPC-oriented SLM with structured retrieval and knowledge graph driven context can improve the quality of generated parallel code while maintaining the efficiency advantages of smaller models. More broadly, this work explores whether explicit external knowledge representations can serve as an effective alternative to relying solely on increasingly larger language models for specialised HPC programming tasks.

= Background and Related Work <sec:bg>

== Knowledge Graphs for Code Generation
Recent research has explored the use of Knowlegdge Graphs (KGs) and structured retrieval systems to augment language models for software engineering and code generation tasks. A key motivation behind these approaches is that language models often struggle with large codebases, complex dependencies, and domain specific reasoning, while structured external knowledge can provide more precise and controllable context.

One line of work #cite(<Athale_2025>) focuses on repository-level code generation using knowledge graphs constructed from software structure. In these systems, source code is decomposed into entities such as classes, methods, functions, and attributes using Abstract Syntax Tree (AST) parsing. Relationships between these entities are then represented within a graph structure. Additional semantic information, including documentation, comments, and LLM-generated descriptions of code intent, is also incorporated in the graph. Retrieval is performed using a hybrid approach combining lexical search over identifiers, and semantic vector retrieval over embedded documentation. Relevant nodes are then expanded through graph traversal and pruned before being supplied to the language model as contextual information.

Another related direction #cite(<saberi2025contextaugmentedcodegenerationusing>) investigates programmable knowledge graphs for Retrieval-Augmented Generation (RAG). These approaches represent code and documentation as Directed Acyclic Graphs (DAGs), where nodes may correspond to classes, functions, documentation. To reduce noise, retrieved nodes are filtered based on semantic similarity to the query. Multiple candidate generations are then produced under different retrieval settings and re-ranked using syntactic validation, runtime correctness checks, and semantic similarity to the original query in order to select the most relevant final output.

Knowledge Graphs have also been explored in the HPC domain for tasks such as automated test generation. HPCAgentTester #cite(<karanjai2025hpcagenttestermultiagentllmapproach>) constructs a knowledge graph encoding common HPC bugs, anti-patterns, testing heuristics, and parallel programming vulnerabilities extracted from papers, repositories, and programming standards. This graph is then queried to guide agents responsible for generating HPC-specific unit tests and verification logic.

While these prior works demonstrate the value of structured retrieval and graph-based augmentation, most existing approaches focus primarily on repository structure, software dependencies, or testing workflows. In contrast, our work focuses specifically on modelling HPC optimisation knowledge itself, by capturing relationships between graph properties, parallelisation strategies, and performance bottlenecks within a domain-specific ontology

== LLMs and Agentic AI for HPC
Alongside retrieval-based approaches, recent research has increasingly explored the use of LLMs and agentic AI systems for HPC code generation and optimisation. These sytems typically employ iterative workflows, where a language model generates candidate implementations, evaluates correctness and performance, and refines the code using execution feedback.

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
Before introducing retrieval augmentation, we first benchmarked the baseline HPC-Coder model on parallel graph generation tasks in OpenMP and CUDA, derived from the ParEval benchmark suite in order to characterize its strengths and failure modes in HPC code generation.

== Results and Analysis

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
      highest_degree — Validation Error \
      largest_component — Validation Error \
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


= Typst Constructs

#figure(
  placement: none,
  circle(radius: 15pt),
  caption: [A circle representing the Sun.]
) <fig:sun>

In @fig:sun you can see a common representation of the Sun, which is a star that is located at the center of the solar system.

#figure(
  caption: [The Planets of the Solar System and Their Average Distance from the Sun],
  placement: top,
  table(
    // Table styling is not mandated by the IEEE. Feel free to adjust these
    // settings and potentially move them into a set rule.
    columns: (6em, auto),
    align: (left, right),
    inset: (x: 8pt, y: 4pt),
    stroke: (x, y) => if y <= 1 { (top: 0.5pt) },
    fill: (x, y) => if y > 0 and calc.rem(y, 2) == 0  { rgb("#efefef") },

    table.header[Planet][Distance (million km)],
    [Mercury], [57.9],
    [Venus], [108.2],
    [Earth], [149.6],
    [Mars], [227.9],
    [Jupiter], [778.6],
    [Saturn], [1,433.5],
    [Uranus], [2,872.5],
    [Neptune], [4,495.1],
  )
) <tab:planets>

In @tab:planets, you see the planets of the solar system and their average distance from the Sun.

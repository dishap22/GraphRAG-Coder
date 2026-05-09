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
      name: "Sachi Thonse",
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
#lorem(45)

$ a + b = gamma $ <eq:gamma>

#lorem(80)

#figure(
  placement: none,
  circle(radius: 15pt),
  caption: [A circle representing the Sun.]
) <fig:sun>

In @fig:sun you can see a common representation of the Sun, which is a star that is located at the center of the solar system.

#lorem(120)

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
The distances were calculated with @eq:gamma that we presented in @sec:bg.

#lorem(240)

#lorem(240)

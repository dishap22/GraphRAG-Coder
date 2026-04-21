CREATE CONSTRAINT UNIQUE_IMPORT_NAME FOR (node:`UNIQUE IMPORT LABEL`) REQUIRE (node.`UNIQUE IMPORT ID`) IS UNIQUE;
UNWIND [{_id:20, properties:{side_effects:"Writes to shared Parents array using CAS.", purpose:"Atomically sets parent of vertex d to s using CAS if d is unvisited (Parents[d] == -1).", signature:"UPDATE(s, d)"}}, {_id:21, properties:{side_effects:"None (read-only).", signature:"COND(i)", purpose:"Returns true if vertex i has not yet been visited (Parents[i] == -1)."}}, {_id:22, properties:{side_effects:"Writes to NumPaths and Dependency arrays.", signature:"Visit(i)", purpose:"Initialises path count and dependency score for vertex i during BC computation."}}, {_id:23, properties:{side_effects:"Atomic increment on NumPaths[d].", purpose:"Accumulates shortest path counts to vertex d through source s during forward pass.", signature:"PathsUpdate(s, d)"}}, {_id:24, properties:{side_effects:"Writes to Dependency array.", signature:"DepUPDATE(s, d)", purpose:"Propagates dependency scores backward from d to s during reverse pass."}}, {_id:25, properties:{side_effects:"None (read-only).", signature:"COND(i)", purpose:"Checks whether vertex i is on the correct BFS level for current pass."}}, {_id:26, properties:{side_effects:"Writes to radii estimate array.", signature:"RADIUPDATE(s, d)", purpose:"Propagates radii estimation value from source s to destination d."}}, {_id:27, properties:{side_effects:"None (read-only).", signature:"ORCORY(i)", purpose:"Condition check for radii estimation, returns true if vertex i needs further processing."}}, {_id:28, properties:{side_effects:"Atomic add to PageRank contribution array.", purpose:"Accumulates PageRank contribution from s to d.", signature:"PRUPDATE(s, d)"}}, {_id:29, properties:{side_effects:"Updates PageRank array; flags active vertices.", purpose:"Computes new PageRank value for vertex i and checks convergence.", signature:"PRCALCCOMPUTE(i)"}}, {_id:30, properties:{side_effects:"Writes to distance array using WRITEMIN.", purpose:"Relaxes edge (s,d) with weight w; updates distance to d if shorter path found.", signature:"BFUPDATE(s, d, w)"}}, {_id:31, properties:{side_effects:"Resets inNextFrontier flag.", signature:"BFRESET(s)", purpose:"Resets vertex s for the next round of Bellman-Ford relaxation."}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:AlgorithmFunction;
UNWIND [{_id:44, properties:{cpu_gpu:"CPU", memory:"large shared memory", cores:40, compiler:"g++ with Cilk Plus / OpenMP / Intel icpc", architecture:"Intel Nehalem (2 x 10-core + hyperthreading)"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Hardware;
UNWIND [{_id:0, properties:{year:2013, contribution_summary:"A lightweight framework for shared-memory parallel graph processing using two primitives: edgeMap and vertexMap, with automatic switching between sparse and dense traversal modes.", title:"Ligra: A Lightweight Graph Processing Framework for Shared Memory", doi:"https://dl.acm.org/doi/10.1145/2517327.2442530", authors:["Julian Shun", "Guy E. Blelloch"]}}, {_id:1, properties:{year:2012, contribution_summary:"Introduces direction-optimizing BFS that switches between top-down and bottom-up traversal for improved performance.", title:"Direction-Optimizing Breadth-First Search", doi:"https://www.scottbeamer.net/pubs/beamer-sc2012.pdf", authors:["Scott Beamer", "Krste Asanovic", "David Patterson"]}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Paper;
UNWIND [{_id:2, properties:{name:"Ligra", language:"C++", repository_url:"https://github.com/jshun/ligra", paper_reference:"https://dl.acm.org/doi/10.1145/2517327.2442530"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Framework;
UNWIND [{_id:41, properties:{graph_type:"Power-law / Scale-free", directed:true, nodes:134217728, edges:2147483648, source:"Synthetic (RMAT generator)"}}, {_id:42, properties:{graph_type:"Social network / Scale-free", directed:true, nodes:41652230, edges:1468365182, source:"Twitter crawl"}}, {_id:43, properties:{graph_type:"Web graph / Scale-free", directed:true, nodes:1413511394, edges:6636600779, source:"Yahoo web crawl"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Dataset;
UNWIND [{_id:45, properties:{compiler_flags:"CILK=1", thread_count:40}}, {_id:46, properties:{compiler_flags:"CILK=1", thread_count:40}}, {_id:47, properties:{compiler_flags:"CILK=1", thread_count:40}}, {_id:48, properties:{compiler_flags:"CILK=1", thread_count:40}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Experiment;
UNWIND [{_id:3, properties:{memory_layout:"CSR (Compressed Sparse Row)", directed:true, representation_type:"Adjacency Array", format:"Graph", weighted:false}}, {_id:4, properties:{directed:false, memory_layout:"Adaptive: sparse list or dense boolean array", representation_type:"Hybrid", format:"vertexSubset", weighted:false}}, {_id:5, properties:{directed:false, memory_layout:"List of vertex IDs", representation_type:"Array of vertex IDs, e.g. [2, 3, 4]", format:"Sparse Representation", weighted:false}}, {_id:6, properties:{directed:false, memory_layout:"Boolean array of size |V|", representation_type:"Boolean array, e.g. [0, 0, 1, 1, 1, 0, 0]", format:"Dense Representation", weighted:false}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:DataStructure;
UNWIND [{_id:19, properties:{applicability_conditions:"Graphs where frontier can grow large, such as social networks with small diameter.", variant_name:"Direction-Optimizing BFS", key_idea:"Switches between top-down (sparse, push) and bottom-up (dense, pull) traversal based on the frontier size to reduce redundant edge checks."}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:AlgorithmVariant;
UNWIND [{_id:32, properties:{trigger_condition:"|U| + sum(outgoing edges of U) > |E| / 20", overhead:"Threshold computation each round", description:"Hybrid mode switching between sparse (top-down) and dense (bottom-up) traversal in EDGEMAP based on frontier size.", benefit:"Avoids redundant edge checks in large frontiers; significantly reduces work in power-law graphs."}}, {_id:33, properties:{trigger_condition:"Frontier is small relative to graph size", overhead:"High per-edge cost when frontier is large", description:"Sparse (top-down) traversal: iterate over vertices in the frontier and visit their outgoing edges.", benefit:"Efficient for small frontiers; avoids scanning all vertices."}}, {_id:34, properties:{trigger_condition:"Frontier is large (above threshold |E|/20)", overhead:"Scans all unvisited vertices each round", description:"Dense (bottom-up) traversal: iterate over unvisited vertices and check if any neighbor is in the frontier.", benefit:"Avoids checking edges of high-degree frontier vertices multiple times."}}, {_id:35, properties:{trigger_condition:"Multiple threads may write to the same vertex concurrently", overhead:"Atomic instruction cost", description:"Compare-And-Swap (CAS) atomic operation for concurrent writes.", benefit:"Ensures correctness without locks in parallel updates."}}, {_id:36, properties:{trigger_condition:"Multiple threads may increment the same counter", overhead:"Atomic instruction cost", description:"Atomic increment for accumulating counters (e.g., path counts in BC).", benefit:"Correct concurrent accumulation without data races."}}, {_id:37, properties:{trigger_condition:"Multiple threads competing to set the shortest distance", overhead:"Atomic instruction cost", description:"Atomic WRITEMIN operation to update a value only if the new value is smaller.", benefit:"Correct shortest-path relaxation in parallel Bellman-Ford."}}, {_id:38, properties:{trigger_condition:"Multiple source vertices may activate the same destination", overhead:"Deduplication pass cost", description:"Removal of duplicate vertices from the output VertexSubset after edgeMap.", benefit:"Prevents redundant computation in subsequent rounds."}}, {_id:39, properties:{trigger_condition:"Multiple edges or vertices can be processed independently", overhead:"Thread scheduling and synchronisation overhead", description:"Parallel inner loops using Cilk Plus, OpenMP, or Intel icpc for concurrent edge processing.", benefit:"Exploits multi-core parallelism for speedup."}}, {_id:40, properties:{trigger_condition:"Graph is undirected/symmetric", overhead:"Negligible", description:"Symmetric graph flag (-s) that enables processing of undirected graphs without storing both directions explicitly.", benefit:"Halves memory usage and edge processing cost for undirected graphs."}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Optimization;
UNWIND [{_id:49, properties:{file_path:"apps/BFS.C", function_name:"BFS", language:"C++", repository:"https://github.com/jshun/ligra"}}, {_id:50, properties:{file_path:"apps/BC.C", function_name:"BC", language:"C++", repository:"https://github.com/jshun/ligra"}}, {_id:51, properties:{file_path:"apps/PageRank.C", function_name:"PageRank", language:"C++", repository:"https://github.com/jshun/ligra"}}, {_id:52, properties:{file_path:"apps/Components.C", function_name:"Components", language:"C++", repository:"https://github.com/jshun/ligra"}}, {_id:53, properties:{file_path:"apps/BellmanFord.C", function_name:"BellmanFord", language:"C++", repository:"https://github.com/jshun/ligra"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Implementation;
UNWIND [{_id:13, properties:{complexity:"O(V + E)", name:"Breadth-First Search", description:"Traverses graph level by level from a source vertex, computing shortest hop distance to all reachable vertices.", category:"traversal"}}, {_id:14, properties:{complexity:"O(V + E)", name:"Graph Radii Estimation", description:"Estimates the radius of a graph using multi-source BFS propagation.", category:"structural"}}, {_id:15, properties:{complexity:"O(V + E)", name:"Connected Components", description:"Finds all connected components in an undirected graph.", category:"structural"}}, {_id:16, properties:{complexity:"O(iterations * (V + E))", name:"PageRank", description:"Computes the PageRank score of each vertex by iterative propagation of rank values.", category:"centrality"}}, {_id:17, properties:{complexity:"O(V * (V + E))", name:"Betweenness Centrality", description:"Computes centrality score for each vertex based on the number of shortest paths passing through it.", category:"centrality"}}, {_id:18, properties:{complexity:"O(V * E)", name:"Bellman-Ford", description:"Computes single-source shortest paths in graphs that may have negative edge weights.", category:"shortest_path"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Algorithm;
UNWIND [{_id:7, properties:{name:"VertexSubset", callback_signature:"N/A", description:"Represents a subset of vertices, e.g. the frontier in BFS. Stored in sparse or dense format depending on size.", parameters:"Set of vertex IDs or boolean array over all vertices"}}, {_id:8, properties:{name:"EDGEMAP", callback_signature:"edgeMap(G, U, F, C) -> VertexSubset", description:"Applies a function F over all edges touching active vertices U where destination vertex matches condition C. Dynamically selects sparse or dense traversal.", parameters:"Graph G, VertexSubset U, Function F(source, dest), Condition C(dest)"}}, {_id:9, properties:{name:"EDGEMAPSPARSE", callback_signature:"edgeMapSparse(G, U, F, C) -> sparse VertexSubset", description:"Top-down traversal over edges of active vertices. Efficient for small frontiers.", parameters:"Graph G, VertexSubset U, Function F, Condition C"}}, {_id:10, properties:{name:"EDGEMAPDENSE", callback_signature:"edgeMapDense(G, U, F, C) -> dense VertexSubset", description:"Bottom-up traversal over all unvisited vertices. Efficient for large frontiers.", parameters:"Graph G, VertexSubset U, Function F, Condition C"}}, {_id:11, properties:{name:"VERTEXMAP", callback_signature:"vertexMap(U, F) -> void", description:"Applies a function over every vertex in a VertexSubset.", parameters:"VertexSubset U, Function F(vertex)"}}, {_id:12, properties:{name:"SIZE", callback_signature:"size(U) -> int", description:"Returns the number of vertices in a VertexSubset.", parameters:"VertexSubset U"}}] AS row
CREATE (n:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row._id}) SET n += row.properties SET n:Abstraction;
UNWIND [{start: {_id:2}, end: {_id:8}, properties:{}}, {start: {_id:2}, end: {_id:11}, properties:{}}, {start: {_id:2}, end: {_id:7}, properties:{}}, {start: {_id:2}, end: {_id:12}, properties:{}}, {start: {_id:2}, end: {_id:9}, properties:{}}, {start: {_id:2}, end: {_id:10}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PROVIDES]->(end) SET r += row.properties;
UNWIND [{start: {_id:13}, end: {_id:4}, properties:{}}, {start: {_id:13}, end: {_id:3}, properties:{}}, {start: {_id:16}, end: {_id:4}, properties:{}}, {start: {_id:17}, end: {_id:4}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:USES_STRUCTURE]->(end) SET r += row.properties;
UNWIND [{start: {_id:32}, end: {_id:13}, properties:{}}, {start: {_id:32}, end: {_id:14}, properties:{}}, {start: {_id:32}, end: {_id:17}, properties:{}}, {start: {_id:33}, end: {_id:13}, properties:{}}, {start: {_id:34}, end: {_id:13}, properties:{}}, {start: {_id:35}, end: {_id:13}, properties:{}}, {start: {_id:36}, end: {_id:17}, properties:{}}, {start: {_id:37}, end: {_id:18}, properties:{}}, {start: {_id:38}, end: {_id:13}, properties:{}}, {start: {_id:38}, end: {_id:17}, properties:{}}, {start: {_id:39}, end: {_id:13}, properties:{}}, {start: {_id:39}, end: {_id:16}, properties:{}}, {start: {_id:40}, end: {_id:15}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:APPLIES_TO]->(end) SET r += row.properties;
UNWIND [{start: {_id:49}, end: {_id:20}, properties:{}}, {start: {_id:49}, end: {_id:21}, properties:{}}, {start: {_id:50}, end: {_id:22}, properties:{}}, {start: {_id:50}, end: {_id:23}, properties:{}}, {start: {_id:50}, end: {_id:24}, properties:{}}, {start: {_id:51}, end: {_id:28}, properties:{}}, {start: {_id:51}, end: {_id:29}, properties:{}}, {start: {_id:53}, end: {_id:30}, properties:{}}, {start: {_id:53}, end: {_id:31}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:IMPLEMENTATION_OF]->(end) SET r += row.properties;
UNWIND [{start: {_id:49}, end: {_id:2}, properties:{}}, {start: {_id:50}, end: {_id:2}, properties:{}}, {start: {_id:51}, end: {_id:2}, properties:{}}, {start: {_id:52}, end: {_id:2}, properties:{}}, {start: {_id:53}, end: {_id:2}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PART_OF]->(end) SET r += row.properties;
UNWIND [{start: {_id:4}, end: {_id:5}, properties:{}}, {start: {_id:4}, end: {_id:6}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:HAS_REPRESENTATION]->(end) SET r += row.properties;
UNWIND [{start: {_id:13}, end: {_id:20}, properties:{}}, {start: {_id:13}, end: {_id:21}, properties:{}}, {start: {_id:17}, end: {_id:22}, properties:{}}, {start: {_id:17}, end: {_id:23}, properties:{}}, {start: {_id:17}, end: {_id:24}, properties:{}}, {start: {_id:17}, end: {_id:25}, properties:{}}, {start: {_id:14}, end: {_id:26}, properties:{}}, {start: {_id:14}, end: {_id:27}, properties:{}}, {start: {_id:16}, end: {_id:28}, properties:{}}, {start: {_id:16}, end: {_id:29}, properties:{}}, {start: {_id:18}, end: {_id:30}, properties:{}}, {start: {_id:18}, end: {_id:31}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:DEFINES]->(end) SET r += row.properties;
UNWIND [{start: {_id:45}, end: {_id:44}, properties:{}}, {start: {_id:46}, end: {_id:44}, properties:{}}, {start: {_id:47}, end: {_id:44}, properties:{}}, {start: {_id:48}, end: {_id:44}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:ON_HARDWARE]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:41}, properties:{}}, {start: {_id:0}, end: {_id:42}, properties:{}}, {start: {_id:0}, end: {_id:43}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:USES_DATASET]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:32}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PROPOSES]->(end) SET r += row.properties;
UNWIND [{start: {_id:2}, end: {_id:13}, properties:{}}, {start: {_id:2}, end: {_id:14}, properties:{}}, {start: {_id:2}, end: {_id:15}, properties:{}}, {start: {_id:2}, end: {_id:16}, properties:{}}, {start: {_id:2}, end: {_id:17}, properties:{}}, {start: {_id:2}, end: {_id:18}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:IMPLEMENTS]->(end) SET r += row.properties;
UNWIND [{start: {_id:45}, end: {_id:41}, properties:{}}, {start: {_id:46}, end: {_id:42}, properties:{}}, {start: {_id:47}, end: {_id:43}, properties:{}}, {start: {_id:48}, end: {_id:42}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:ON_DATASET]->(end) SET r += row.properties;
UNWIND [{start: {_id:2}, end: {_id:3}, properties:{}}, {start: {_id:2}, end: {_id:4}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:USES]->(end) SET r += row.properties;
UNWIND [{start: {_id:1}, end: {_id:19}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PROPOSES]->(end) SET r += row.properties;
UNWIND [{start: {_id:45}, end: {_id:13}, properties:{}}, {start: {_id:46}, end: {_id:13}, properties:{}}, {start: {_id:47}, end: {_id:13}, properties:{}}, {start: {_id:48}, end: {_id:16}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:RUNS_ALGORITHM]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:8}, properties:{}}, {start: {_id:0}, end: {_id:11}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PROPOSES]->(end) SET r += row.properties;
UNWIND [{start: {_id:13}, end: {_id:19}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:HAS_VARIANT]->(end) SET r += row.properties;
UNWIND [{start: {_id:32}, end: {_id:2}, properties:{}}, {start: {_id:33}, end: {_id:2}, properties:{}}, {start: {_id:34}, end: {_id:2}, properties:{}}, {start: {_id:35}, end: {_id:2}, properties:{}}, {start: {_id:36}, end: {_id:2}, properties:{}}, {start: {_id:37}, end: {_id:2}, properties:{}}, {start: {_id:38}, end: {_id:2}, properties:{}}, {start: {_id:39}, end: {_id:2}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:IMPLEMENTED_IN]->(end) SET r += row.properties;
UNWIND [{start: {_id:45}, end: {_id:2}, properties:{}}, {start: {_id:46}, end: {_id:2}, properties:{}}, {start: {_id:47}, end: {_id:2}, properties:{}}, {start: {_id:48}, end: {_id:2}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:ON_FRAMEWORK]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:2}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:PROPOSES]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:2}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:EVALUATES]->(end) SET r += row.properties;
UNWIND [{start: {_id:13}, end: {_id:8}, properties:{}}, {start: {_id:13}, end: {_id:11}, properties:{}}, {start: {_id:13}, end: {_id:12}, properties:{}}, {start: {_id:14}, end: {_id:8}, properties:{}}, {start: {_id:15}, end: {_id:8}, properties:{}}, {start: {_id:15}, end: {_id:11}, properties:{}}, {start: {_id:16}, end: {_id:8}, properties:{}}, {start: {_id:16}, end: {_id:11}, properties:{}}, {start: {_id:17}, end: {_id:8}, properties:{}}, {start: {_id:17}, end: {_id:11}, properties:{}}, {start: {_id:18}, end: {_id:8}, properties:{}}, {start: {_id:18}, end: {_id:11}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:USES]->(end) SET r += row.properties;
UNWIND [{start: {_id:45}, end: {_id:32}, properties:{}}, {start: {_id:46}, end: {_id:32}, properties:{}}, {start: {_id:48}, end: {_id:39}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:USES_OPTIMIZATION]->(end) SET r += row.properties;
UNWIND [{start: {_id:0}, end: {_id:13}, properties:{}}, {start: {_id:0}, end: {_id:16}, properties:{}}, {start: {_id:0}, end: {_id:17}, properties:{}}, {start: {_id:0}, end: {_id:14}, properties:{}}, {start: {_id:0}, end: {_id:15}, properties:{}}, {start: {_id:0}, end: {_id:18}, properties:{}}] AS row
MATCH (start:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.start._id})
MATCH (end:`UNIQUE IMPORT LABEL`{`UNIQUE IMPORT ID`: row.end._id})
CREATE (start)-[r:EVALUATES]->(end) SET r += row.properties;
MATCH (n:`UNIQUE IMPORT LABEL`)  WITH n LIMIT 20000 REMOVE n:`UNIQUE IMPORT LABEL` REMOVE n.`UNIQUE IMPORT ID`;
DROP CONSTRAINT UNIQUE_IMPORT_NAME;

from typing import List, Any, Dict, Set, Tuple, Optional
import math
from collections import deque
from core.interfaces import Pruner, GraphNode

class FlowBasedPruner(Pruner):
    """
    Implements a PathRAG-style graph propagation module for context pruning.
    
    This pruner uses a relation-aware iterative propagation model based on Personalized PageRank (PPR) 
    and graph diffusion principles. Graph diffusion accounts for multiple paths 
    and structural importance by allowing "resource" to flow through the graph, with a restart 
    probability that grounds the retrieval in the original seed nodes.
    
    Mathematical Model (Personalized PageRank):
    R_{k+1} = alpha * W * R_k + (1 - alpha) * R_0
    
    Where:
    - alpha: Damping factor (probability of continuing the walk).
    - W: Row-normalized transition matrix (weighted by relationship types and properties).
    - R_k: Resource vector at iteration k.
    - R_0: Personalization vector (initial seed scores).
    
    Normalization stabilizes propagation by ensuring the total resource in the system 
    is conserved (or decayed) and prevents high-degree hubs from unfairly dominating 
    the retrieval results.
    """
    
    def __init__(
        self, 
        alpha: float = 0.85, 
        pruning_threshold: float = 0.01, 
        max_depth: int = 3,
        max_iterations: int = 20,
        tol: float = 1e-6,
        weight_property: str = "weight",
        relation_type_weights: Optional[Dict[str, float]] = None,
        use_normalization: bool = True
    ):
        """
        Initialize the pruner with propagation hyperparameters.
        
        :param alpha: The damping factor (0.0 to 1.0). Higher values allow deeper exploration.
        :param pruning_threshold: Minimum score required for a node to be retained.
        :param max_depth: Maximum hop distance from seeds for subgraph extraction.
        :param max_iterations: Maximum number of propagation iterations.
        :param tol: Convergence tolerance for L2 norm of score delta.
        :param weight_property: The relationship property to use for weights (defaults to 1.0 if missing).
        :param relation_type_weights: Dictionary mapping relation types to importance weights.
        :param use_normalization: Whether to normalize edge weights by out-degree (stochastic matrix).
        """
        self.alpha = alpha
        self.pruning_threshold = pruning_threshold
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.tol = tol
        self.weight_property = weight_property
        self.relation_type_weights = relation_type_weights or {
            "CITES": 1.0,
            "MENTIONS": 0.3,
            "AUTHORED": 0.8
        }
        self.use_normalization = use_normalization

    def prune(self, nodes: List[GraphNode], query: str, driver: Any = None) -> List[GraphNode]:
        """
        Prunes the graph by propagating scores from seed nodes across their neighborhood.
        """
        if not driver:
            return nodes

        if not nodes:
            return []

        seed_ids = [node.id for node in nodes]
        seed_scores = {node.id: node.score for node in nodes}
        
        # Fetch Local Subgraph (Nodes and directed Relationships)
        # Fetch the subgraph up to max_depth to perform propagation in-memory.
        subgraph_data = self._fetch_subgraph(driver, seed_ids)
        if not subgraph_data:
            return nodes

        # Iterative Propagation
        final_scores, metadata = self._propagate_resource(
            seed_scores=seed_scores,
            adj_list=subgraph_data["adj"],
            nodes_info=subgraph_data["nodes"]
        )

        # Filter and Rank
        pruned_nodes = []
        for node_id, score in final_scores.items():
            if score >= self.pruning_threshold:
                info = subgraph_data["nodes"][node_id]
                node_meta = metadata[node_id]
                
                new_node = GraphNode(
                    id=str(node_id),
                    labels=info["labels"],
                    properties=info["properties"],
                    score=float(score),
                    retrieval_metadata={
                        "propagated_score": float(score),
                        "top_contributing_seeds": node_meta["top_seeds"],
                        "min_hop_depth": node_meta["depth"],
                        "weighted_rel_freqs": node_meta["rel_freqs"],
                        "approx_path_count": node_meta["paths"],
                        "immediate_predecessors": node_meta["predecessors"]
                    }
                )
                pruned_nodes.append(new_node)

        # Sort by propagated score
        pruned_nodes.sort(key=lambda x: x.score, reverse=True)
        
        print(f"PathRAGPruner: Expanded from {len(nodes)} seeds to {len(pruned_nodes)} nodes (threshold={self.pruning_threshold}).")
        return pruned_nodes

    def _fetch_subgraph(self, driver: Any, seed_ids: List[str]) -> Dict[str, Any]:
        """
        Efficiently fetches nodes and directed edges within max_depth of seeds.
        Uses a single Cypher query to avoid repeated round-trips.
        """
        cypher = """
        MATCH (seed) WHERE elementId(seed) IN $seed_ids
        CALL apoc.path.subgraphAll(seed, {
            maxDepth: $max_depth,
            relationshipFilter: '>',
            labelFilter: ''
        }) YIELD nodes, relationships
        RETURN 
            [n IN nodes | {
                id: elementId(n), 
                labels: labels(n), 
                properties: properties(n)
            }] AS nodes,
            [r IN relationships | {
                start: elementId(startNode(r)),
                end: elementId(endNode(r)),
                type: type(r),
                weight: coalesce(r[$weight_prop], 1.0)
            }] AS edges
        """
        try:
            with driver.session() as session:
                result = session.run(
                    cypher, 
                    seed_ids=seed_ids, 
                    max_depth=self.max_depth,
                    weight_prop=self.weight_property
                )
                
                all_nodes_dict = {}
                all_edges = []
                
                for record in result:
                    for n in record["nodes"]:
                        all_nodes_dict[n["id"]] = n
                    for e in record["edges"]:
                        all_edges.append(e)
                
                if not all_nodes_dict:
                    return {}

                adj = {}
                for edge in all_edges:
                    u, v = edge["start"], edge["end"]
                    if u not in adj: adj[u] = []
                    # Avoid duplicate edges in adjacency list
                    if not any(e["end"] == v and e["type"] == edge["type"] for e in adj[u]):
                        adj[u].append(edge)
                
                return {"nodes": all_nodes_dict, "adj": adj}
        except Exception as e:
            print(f"PathRAGPruner Subgraph Fetch Error: {e}")
            return {}

    def _propagate_resource(
        self, 
        seed_scores: Dict[str, float], 
        adj_list: Dict[str, List[Dict]], 
        nodes_info: Dict[str, Dict]
    ) -> Tuple[Dict[str, float], Dict[str, Dict]]:
        """
        Iterative message passing logic for score propagation.
        Implements Personalized PageRank: R_{k+1} = alpha * W * R_k + (1 - alpha) * R_0
        """
        # Initialize R_0 (Personalization Vector)
        # Normalize seed scores so they sum to 1.0
        total_seed_score = sum(seed_scores.values()) or 1.0
        r0 = {node_id: seed_scores.get(node_id, 0.0) / total_seed_score for node_id in nodes_info}
        
        current_scores = r0.copy()
        
        # Metadata tracking initialization
        # Instead of full paths, we track summary statistics to prevent explosion.
        metadata = {
            node_id: {
                "top_seeds": {node_id: 1.0} if node_id in seed_scores else {},
                "paths": 1.0 if node_id in seed_scores else 0.0,
                "rel_freqs": {},
                "predecessors": set(),
                "depth": 0 if node_id in seed_scores else float('inf')
            } for node_id in nodes_info
        }

        # Iterative Propagation
        for i in range(self.max_iterations):
            new_scores = {node_id: 0.0 for node_id in nodes_info}
            
            # Propagation step: alpha * W * R_k
            for u, edges in adj_list.items():
                if current_scores[u] <= 0:
                    continue
                
                # Calculate effective weights combining relation type weights and property weights
                weighted_edges = []
                for e in edges:
                    rel_weight = self.relation_type_weights.get(e["type"], 1.0)
                    effective_weight = e["weight"] * rel_weight
                    weighted_edges.append((e["end"], e["type"], effective_weight))
                
                # Normalization factor (stochastic matrix row-sum = 1)
                norm = sum(w for _, _, w in weighted_edges) if self.use_normalization else 1.0
                if norm == 0: norm = 1.0
                
                for v, rel_type, weight in weighted_edges:
                    # Transition probability component
                    contribution = current_scores[u] * (weight / norm) * self.alpha
                    new_scores[v] += contribution
                    
                    # Update metadata Summary (approximate)
                    if i < self.max_depth: # Only update structural meta within depth limits
                        # Merge top seeds (keep only top 5 to prevent explosion)
                        for s_id, s_weight in metadata[u]["top_seeds"].items():
                            metadata[v]["top_seeds"][s_id] = metadata[v]["top_seeds"].get(s_id, 0.0) + s_weight * (weight / norm)
                        
                        # Prune seeds if too many
                        if len(metadata[v]["top_seeds"]) > 5:
                            sorted_seeds = sorted(metadata[v]["top_seeds"].items(), key=lambda x: x[1], reverse=True)
                            metadata[v]["top_seeds"] = dict(sorted_seeds[:5])

                        metadata[v]["paths"] += metadata[u]["paths"]
                        metadata[v]["rel_freqs"][rel_type] = metadata[v]["rel_freqs"].get(rel_type, 0.0) + weight
                        metadata[v]["predecessors"].add((u, rel_type))
                        metadata[v]["depth"] = min(metadata[v]["depth"], metadata[u]["depth"] + 1)

            # Restart step: + (1 - alpha) * R_0
            for node_id in nodes_info:
                new_scores[node_id] += (1 - self.alpha) * r0[node_id]

            # Convergence check (L2 Norm)
            # l2_delta = sqrt(sum((new - old)^2))
            l2_delta = math.sqrt(sum((new_scores[nid] - current_scores[nid])**2 for nid in nodes_info))
            current_scores = new_scores
            
            if l2_delta < self.tol:
                break

        # Post-process metadata for output
        for node_id in metadata:
            # Log-scale the path count for readability
            metadata[node_id]["paths"] = round(math.log1p(metadata[node_id]["paths"]), 2)
            # Convert predecessors to list of strings for JSON compatibility
            metadata[node_id]["predecessors"] = [f"{u}-[{t}]->" for u, t in list(metadata[node_id]["predecessors"])[:10]]
            # Round seed weights
            metadata[node_id]["top_seeds"] = {sid: round(w, 4) for sid, w in metadata[node_id]["top_seeds"].items()}

        return current_scores, metadata

    def _prepare_vectorized_components(
        self, 
        seed_scores: Dict[str, float], 
        adj_list: Dict[str, List[Dict]], 
        nodes_info: Dict[str, Dict]
    ) -> Tuple[Any, Any, Dict[str, int]]:
        """
        Prepares sparse components for vectorized propagation (future optimization).
        Maps node IDs to indices and constructs the transition matrix W and seed vector R0.
        
        :return: (W, R0, id_to_idx)
            W: Transition matrix (normalized)
            R0: Initial resource vector
            id_to_idx: Mapping from node elementId to matrix index
        """
        import numpy as np
        
        node_ids = list(nodes_info.keys())
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        n = len(node_ids)
        
        # R0 Vector
        total_seed_score = sum(seed_scores.values()) or 1.0
        r0 = np.zeros(n)
        for s_id, s_score in seed_scores.items():
            if s_id in id_to_idx:
                r0[id_to_idx[s_id]] = s_score / total_seed_score
                
        # Transition Matrix W (u -> v)
        # We use a coordinate format (row, col, data)
        rows, cols, data = [], [], []
        
        for u, edges in adj_list.items():
            u_idx = id_to_idx[u]
            
            # Calculate normalization for this row
            weighted_edges = []
            for e in edges:
                rel_weight = self.relation_type_weights.get(e["type"], 1.0)
                weighted_edges.append((e["end"], e["weight"] * rel_weight))
            
            row_sum = sum(w for _, w in weighted_edges) if self.use_normalization else 1.0
            if row_sum == 0: row_sum = 1.0
            
            for v_id, weight in weighted_edges:
                if v_id in id_to_idx:
                    rows.append(u_idx)
                    cols.append(id_to_idx[v_id])
                    data.append(weight / row_sum)
                    
        # Construct matrix (Row-normalized transition matrix)
        # We use dense numpy for compatibility, but can be easily converted to sparse
        W = np.zeros((n, n))
        for r, c, d in zip(rows, cols, data):
            W[r, c] = d
                
        return W, r0, id_to_idx

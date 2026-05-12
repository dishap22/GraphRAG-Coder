from typing import List, Any, Dict
from core.interfaces import Pruner, GraphNode

class FlowBasedPruner(Pruner):
    """
    Implements a flow-based pruning algorithm inspired by PathRAG.
    It takes retrieved seed nodes and uses a distance-aware decay penalty
    to calculate a flow score (resource) for each node.
    Nodes falling below the pruning threshold are discarded.
    """
    def __init__(self, decay_rate: float = 0.5, pruning_threshold: float = 0.1, max_depth: int = 2):
        self.decay_rate = decay_rate
        self.pruning_threshold = pruning_threshold
        self.max_depth = max_depth

    def prune(self, nodes: List[GraphNode], query: str, driver: Any = None) -> List[GraphNode]:
        if not driver:
            print("FlowBasedPruner: No driver provided. Returning original nodes.")
            return nodes

        if not nodes:
            return []

        # R_u: Resource of seed nodes. Using their initial retrieval score.
        seed_resources = {node.id: node.score for node in nodes}
        seed_ids = list(seed_resources.keys())
        
        # query the graph to find shortest paths from seed nodes up to max_depth
        cypher_query = """
        UNWIND $seed_ids AS seed_id
        MATCH (seed) WHERE elementId(seed) = seed_id
        // Find paths up to max_depth
        MATCH p = shortestPath((seed)-[*0..$max_depth]-(other))
        RETURN seed_id, 
               elementId(other) AS other_id, 
               length(p) AS dist, 
               labels(other) AS labels, 
               properties(other) AS properties
        """
        
        # map node_id -> flow score
        flow_scores: Dict[str, float] = {}
        # node metadata to reconstruct GraphNode
        node_metadata: Dict[str, Dict[str, Any]] = {}

        try:
            with driver.session() as session:
                result = session.run(cypher_query, seed_ids=seed_ids, max_depth=self.max_depth)
                for record in result:
                    seed_id = record["seed_id"]
                    other_id = record["other_id"]
                    dist = record["dist"]
                    
                    # compute resource propagation: R_u * lambda^d
                    r_u = seed_resources.get(seed_id, 1.0)
                    flow_contribution = r_u * (self.decay_rate ** dist)
                    
                    if other_id not in flow_scores:
                        flow_scores[other_id] = 0.0
                    flow_scores[other_id] += flow_contribution
                    
                    if other_id not in node_metadata:
                        node_metadata[other_id] = {
                            "labels": record["labels"],
                            "properties": record["properties"]
                        }
        except Exception as e:
            print(f"FlowBasedPruner Error during query execution: {e}")
            return nodes

        pruned_nodes = []
        for node_id, flow_score in flow_scores.items():
            if flow_score > self.pruning_threshold:
                meta = node_metadata[node_id]
                new_node = GraphNode(
                    id=str(node_id),
                    labels=meta["labels"],
                    properties=meta["properties"],
                    score=flow_score,
                    retrieval_metadata={"flow_score": flow_score}
                )
                pruned_nodes.append(new_node)

        # sort descending by flow score
        pruned_nodes.sort(key=lambda x: x.score, reverse=True)
        print(f"FlowBasedPruner: Pruned from {len(nodes)} seed nodes to {len(pruned_nodes)} nodes using threshold {self.pruning_threshold}.")
        
        return pruned_nodes

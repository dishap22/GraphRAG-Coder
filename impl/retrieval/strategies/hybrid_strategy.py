from typing import List, Any, Dict
from core.interfaces import RetrievalStrategy, GraphNode

class HybridRetrievalStrategy(RetrievalStrategy):
    def __init__(self, 
                 vector_strategy: RetrievalStrategy, 
                 cypher_strategy: RetrievalStrategy, 
                 vector_weight: float = 0.75, 
                 cypher_weight: float = 0.25):
        """
        Hybrid retrieval combining semantic vector search and cypher heuristic search.
        Uses a weighted scoring function to merge results by stable elementId.
        """
        self.vector_strategy = vector_strategy
        self.cypher_strategy = cypher_strategy
        self.vector_weight = vector_weight
        self.cypher_weight = cypher_weight

    def unload(self):
        """Unload models in component strategies."""
        if hasattr(self.vector_strategy, 'unload'):
            self.vector_strategy.unload()
        if hasattr(self.cypher_strategy, 'unload'):
            self.cypher_strategy.unload()

    def retrieve(self, query: str, driver: Any) -> List[GraphNode]:
        # Execute both strategies independently
        vector_results = self.vector_strategy.retrieve(query, driver)
        cypher_results = self.cypher_strategy.retrieve(query, driver)

        combined: Dict[str, GraphNode] = {}

        # Process vector results
        for node in vector_results:
            node_id = node.id
            if node_id not in combined:
                node.retrieval_metadata = {
                    "vector_score": node.score,
                    "cypher_score": 0.0,
                    "final_score": 0.0,
                    "matched_by": ["vector"]
                }
                combined[node_id] = node
            else:
                # If a duplicate node is returned by the vector strategy itself
                existing_node = combined[node_id]
                existing_node.score = max(existing_node.score, node.score)
                existing_node.retrieval_metadata["vector_score"] = existing_node.score

        # Process cypher results
        for node in cypher_results:
            node_id = node.id
            if node_id in combined:
                existing_node = combined[node_id]
                existing_node.retrieval_metadata["cypher_score"] = node.score
                if "cypher" not in existing_node.retrieval_metadata["matched_by"]:
                    existing_node.retrieval_metadata["matched_by"].append("cypher")
            else:
                node.retrieval_metadata = {
                    "vector_score": 0.0,
                    "cypher_score": node.score,
                    "final_score": 0.0,
                    "matched_by": ["cypher"]
                }
                combined[node_id] = node

        # Calculate final scores and sort
        final_nodes = []
        for node_id, node in combined.items():
            meta = node.retrieval_metadata
            v_score = meta["vector_score"]
            c_score = meta["cypher_score"]
            
            final_score = (v_score * self.vector_weight) + (c_score * self.cypher_weight)
            meta["final_score"] = final_score
            node.score = final_score
            
            final_nodes.append(node)

        # Sort descending by final score
        final_nodes.sort(key=lambda x: x.score, reverse=True)
        
        return final_nodes

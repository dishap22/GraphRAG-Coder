"""
ReliabilityReranker — Unified structural reranker for GraphRAG-Coder.

It uses graph propagation metadata 
(from FlowBasedPruner) to calibrate and order retrieved nodes without 
heavy neural inference or VRAM costs.

Design Rationale:
    1. Structural Over Semantic: High-quality graph retrieval already captures 
       semantic intent. Structural reranking ensures the retrieved subgraphs 
       are topologically sound and grounded.
    2. Zero VRAM: Eliminates the need for cross-encoders, saving GPU memory 
       for the primary generation model.
    3. Graph Propagation Alignment: Directly leverages PPR scores and path 
       metadata to prioritize nodes that are central to the retrieved context.

Scoring Formula:
    Score = (w_propagation * propagation 
             + w_grounding * grounding 
             + w_diversity * diversity 
             + w_pred_diversity * predecessor_diversity) 
            / (1 + w_redundancy * redundancy)

    - Propagation: PPR-based relevance.
    - Grounding: Seed coverage (structural grounding).
    - Diversity: Path count/relation diversity.
    - Predecessor Diversity: Structural importance across different paths.
    - Redundancy: Penalizes overlapping information (structural similarity).
"""

import math
from typing import List, Optional, Dict, Any, Tuple
from core.interfaces import Reranker, GraphNode

# Default weights for the scoring formula
DEFAULT_WEIGHTS = {
    "propagation": 0.4,
    "grounding": 0.2,
    "diversity": 0.15,
    "pred_diversity": 0.15,
    "redundancy": 0.1,
    "label": 0.1,
    "depth_decay": 0.5,
}

# Default label priority weights
DEFAULT_LABEL_PRIORITIES = {
    "Abstraction": 1.0,
    "Algorithm": 0.9,
    "Implementation": 0.8,
    "Variant": 0.7,
    "Concept": 0.6,
    "Metadata": 0.4,
}

class ReliabilityReranker(Reranker):
    """
    Unified reranker that performs retrieval calibration and ordering.
    
    Args:
        weights: Dictionary of scoring weights.
        label_priorities: Mapping of node labels to priority weights.
        top_k: Optional truncation limit.
        enable_lost_middle_mitigation: If True, interleaves nodes to place 
                                       top items at context boundaries.
    """
    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        label_priorities: Optional[Dict[str, float]] = None,
        top_k: Optional[int] = None,
        enable_lost_middle_mitigation: bool = True
    ):
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.label_priorities = {**DEFAULT_LABEL_PRIORITIES, **(label_priorities or {})}
        self.top_k = top_k
        self.enable_lost_middle_mitigation = enable_lost_middle_mitigation

    def rerank(self, nodes: List[GraphNode], query: str) -> List[GraphNode]:
        """
        Calibrate and reorder nodes based on structural reliability.
        """
        if not nodes:
            return []

        # Gather global stats for normalization
        stats = self._gather_stats(nodes)
        
        # Phase 1: Scoring
        scored_nodes = []
        for node in nodes:
            score_data = self._compute_node_score(node, stats)
            node.score = score_data["final_score"]
            
            # Add comprehensive metadata for observability
            node.retrieval_metadata = node.retrieval_metadata or {}
            node.retrieval_metadata.update({
                "reliability_rerank": {
                    "final_score": round(node.score, 4),
                    "components": {k: round(v, 4) for k, v in score_data["components"].items()},
                    "stats": {k: round(v, 4) for k, v in score_data["stats"].items()}
                }
            })
            scored_nodes.append(node)

        # Phase 2: Redundancy filtering (Simple structural overlap penalty)
        # For now, we use a simple label/property overlap proxy for redundancy
        # if w_redundancy is set.
        if self.weights["redundancy"] > 0:
            scored_nodes = self._apply_redundancy_penalty(scored_nodes)

        # Sort by final score descending
        scored_nodes.sort(key=lambda x: x.score, reverse=True)

        # Phase 3: Truncation
        if self.top_k:
            scored_nodes = scored_nodes[:self.top_k]

        # Phase 4: Lost-in-the-middle mitigation
        if self.enable_lost_middle_mitigation and len(scored_nodes) > 2:
            ordered_nodes = self._interleave_nodes(scored_nodes)
        else:
            ordered_nodes = scored_nodes

        print(f"ReliabilityReranker: Processed {len(ordered_nodes)} nodes.")
        return ordered_nodes

    def _gather_stats(self, nodes: List[GraphNode]) -> Dict[str, Any]:
        """Collect global statistics for normalization."""
        max_propagated = 1e-9
        max_paths = 1e-9
        max_preds = 1e-9
        all_seeds = set()

        for node in nodes:
            meta = node.retrieval_metadata or {}
            max_propagated = max(max_propagated, meta.get("propagated_score", node.score))
            max_paths = max(max_paths, meta.get("approx_path_count", 0.0))
            
            preds = meta.get("immediate_predecessors", [])
            max_preds = max(max_preds, len(preds))
            
            seeds = meta.get("top_contributing_seeds", {})
            if isinstance(seeds, dict):
                all_seeds.update(seeds.keys())

        return {
            "max_propagated": max_propagated,
            "max_paths": max_paths,
            "max_preds": max_preds,
            "total_seeds": max(len(all_seeds), 1)
        }

    def _compute_node_score(self, node: GraphNode, stats: Dict[str, Any]) -> Dict[str, Any]:
        """Compute the weighted composite score for a single node."""
        meta = node.retrieval_metadata or {}
        
        # 1. Propagation (PPR)
        prop_raw = meta.get("propagated_score", node.score)
        prop_score = prop_raw / stats["max_propagated"]

        # 2. Grounding (Seed coverage)
        seeds = meta.get("top_contributing_seeds", {})
        n_seeds = len(seeds) if isinstance(seeds, dict) else 0
        grounding_score = n_seeds / stats["total_seeds"]

        # 3. Diversity (Path count)
        paths_raw = meta.get("approx_path_count", 0.0)
        diversity_score = paths_raw / stats["max_paths"] if stats["max_paths"] > 0 else 0.0

        # 4. Predecessor Diversity
        preds = meta.get("immediate_predecessors", [])
        pred_diversity_score = len(preds) / stats["max_preds"] if stats["max_preds"] > 0 else 0.0

        # 5. Hop-depth penalty (Exponential decay)
        depth = meta.get("min_hop_depth", 0)
        if depth == float("inf"): depth = 10
        depth_penalty = math.exp(-self.weights["depth_decay"] * depth)

        # 6. Label Priority
        label_score = 0.0
        for label in node.labels:
            label_score = max(label_score, self.label_priorities.get(label, 0.3))

        # Weighted sum of bonuses
        bonus_score = (
            self.weights["propagation"] * prop_score +
            self.weights["grounding"] * grounding_score +
            self.weights["diversity"] * diversity_score +
            self.weights["pred_diversity"] * pred_diversity_score +
            self.weights["label"] * label_score
        )
        
        # Apply depth penalty to the bonus
        final_score = bonus_score * depth_penalty

        return {
            "final_score": final_score,
            "components": {
                "propagation": prop_score,
                "grounding": grounding_score,
                "diversity": diversity_score,
                "pred_diversity": pred_diversity_score,
                "label": label_score,
                "depth_factor": depth_penalty
            },
            "stats": {
                "raw_propagation": prop_raw,
                "hop_depth": depth,
                "path_count": paths_raw,
                "predecessors": len(preds)
            }
        }

    def _apply_redundancy_penalty(self, nodes: List[GraphNode]) -> List[GraphNode]:
        """
        Apply a simple redundancy penalty based on structural overlap.
        Nodes that share many labels or have similar property names to already 
        higher-ranked nodes are penalized.
        """
        # Sort by preliminary score to process most reliable first
        sorted_nodes = sorted(nodes, key=lambda x: x.score, reverse=True)
        seen_labels = set()
        
        w_red = self.weights["redundancy"]
        
        for i, node in enumerate(sorted_nodes):
            if i == 0:
                continue # First node is never redundant
            
            # Redundancy proxy: label overlap
            overlap = 0
            for label in node.labels:
                if label in seen_labels:
                    overlap += 1
            
            redundancy_factor = overlap / max(len(node.labels), 1)
            # Apply formula: Score / (1 + w_red * redundancy)
            node.score = node.score / (1 + w_red * redundancy_factor)
            
            # Update seen labels
            seen_labels.update(node.labels)
            
            # Record redundancy in metadata
            if node.retrieval_metadata and "reliability_rerank" in node.retrieval_metadata:
                node.retrieval_metadata["reliability_rerank"]["components"]["redundancy_penalty"] = round(redundancy_factor, 4)

        return sorted_nodes

    def _interleave_nodes(self, nodes: List[GraphNode]) -> List[GraphNode]:
        """
        Lost-in-the-middle mitigation: place highest scoring nodes at the 
        beginning and end of the context.
        """
        n = len(nodes)
        front = []
        back = []
        
        # nodes are already sorted by score DESC
        for i, node in enumerate(nodes):
            if i % 2 == 0:
                front.append(node)
            else:
                back.append(node)
        
        # Reverse back list so the 2nd best ends up at the very end
        back.reverse()
        return front + back

from typing import List, Any
from core.interfaces import RetrievalStrategy, GraphNode
from sentence_transformers import SentenceTransformer

MODEL_NAME = 'BAAI/bge-small-en-v1.5'

class VectorRetrievalStrategy(RetrievalStrategy):
    """
    Retrieves nodes using vector similarity (Semantic search).
    Provides high recall.
    """
    
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self.model = None

    def load(self):
        """Load embedding model into VRAM."""
        if self.model:
            return
        print(f"Loading embedding model: {MODEL_NAME}...")
        self.model = SentenceTransformer(MODEL_NAME)

    def unload(self):
        """Unload embedding model and clear VRAM."""
        if not self.model:
            return
        print("Unloading embedding model...")
        del self.model
        self.model = None
        
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def retrieve(self, query: str, driver: Any) -> List[GraphNode]:
        if not driver:
            print("VectorRetrievalStrategy: No Neo4j driver provided.")
            return []
            
        if not self.model:
            self.load()
            
        query_embedding = self.model.encode(query).tolist()
        
        vector_cypher = """
        MATCH (node)
        SEARCH node IN (VECTOR INDEX algorithm_embeddings FOR $query_embedding LIMIT $top_k) SCORE AS score
        RETURN elementId(node) as id, labels(node) as labels, properties(node) as properties, score
        UNION
        MATCH (node)
        SEARCH node IN (VECTOR INDEX variant_embeddings FOR $query_embedding LIMIT $top_k) SCORE AS score
        RETURN elementId(node) as id, labels(node) as labels, properties(node) as properties, score
        ORDER BY score DESC LIMIT $top_k
        """
        
        vector_results = []
        with driver.session() as session:
            try:
                records = session.run(vector_cypher, top_k=self.top_k, query_embedding=query_embedding)
                for r in records:
                    node = GraphNode(
                        id=str(r["id"]), 
                        labels=r["labels"], 
                        properties=r["properties"], 
                        score=r["score"]
                    )
                    vector_results.append(node)
            except Exception as e:
                print(f"Vector search failed (indexes might not be fully populated): {e}")

        # Normalize scores by dividing by max score
        if vector_results:
            max_score = max(node.score for node in vector_results)
            if max_score > 0:
                for node in vector_results:
                    node.score = node.score / max_score
            else:
                for node in vector_results:
                    node.score = 0.0

        return vector_results

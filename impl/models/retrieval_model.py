import re
from core.interfaces import RetrievalModel

class SimpleRetrievalModel(RetrievalModel):
    """
    A simple implementation of RetrievalModel that extracts key parallel programming 
    terms to improve knowledge graph querying.
    """
    
    KEY_TERMS = [
        "openmp", "mpi", "cuda", "parallel", "pthreads", "thread", "vector", 
        "gpu", "hpc", "stencil", "graph", "bfs", "dfs", "shortest path"
    ]

    def process_query(self, query: str) -> str:
        """
        Extracts key terms from the query to form a more focused search or 
        potentially a Cypher query.
        """
        query_lower = query.lower()
        found_terms = [term for term in self.KEY_TERMS if term in query_lower]
        
        if not found_terms:
            return query # Fallback to raw query
        
        # Example of transforming into a keyword-based query for the retriever
        processed = f"Keywords: {', '.join(found_terms)} | Original: {query}"
        return processed

class MockCypherModel(RetrievalModel):
    """
    A mock model that simulates generating a Cypher query from a natural language prompt.
    """
    def process_query(self, query: str) -> str:
        # Mock logic to 'generate' a Cypher query
        if "parallel" in query.lower() and "loop" in query.lower():
            return "MATCH (n:Pattern) WHERE n.name = 'Parallel Loop' RETURN n.snippet"
        return f"MATCH (n:Task) WHERE n.description CONTAINS '{query[:20]}' RETURN n"

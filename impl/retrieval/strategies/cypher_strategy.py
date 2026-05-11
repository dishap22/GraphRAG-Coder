from typing import List, Any
from core.interfaces import RetrievalStrategy, GraphNode

class CypherRetrievalStrategy(RetrievalStrategy):
    """
    Retrieves nodes from Neo4j using a specific Cypher query.
    This provides high precision based on structured relationships or keyword matching,
    with a dynamic heuristic scoring system.
    """
    
    def retrieve(self, query: str, driver: Any) -> List[GraphNode]:
        if not driver:
            print("CypherRetrievalStrategy: No Neo4j driver provided.")
            return []
            
        cypher_query = """
        MATCH (n)
        WHERE n.name IS NOT NULL
        WITH n,
             toLower(n.name) AS node_name,
             toLower($query_text) AS q
        WITH n, node_name, q,
             CASE
                 WHEN q = node_name THEN 1.0
                 WHEN q CONTAINS node_name OR node_name CONTAINS q THEN 0.8
                 WHEN 'Abstraction' IN labels(n) AND (q CONTAINS 'parallel' OR q CONTAINS 'graph' OR q CONTAINS 'ligra') THEN 0.6
                 WHEN n.description IS NOT NULL AND toLower(n.description) CONTAINS q THEN 0.5
                 ELSE 0.0
             END AS score
        WHERE score > 0.0
        RETURN elementId(n) as id, labels(n) as labels, properties(n) as properties, score
        ORDER BY score DESC
        LIMIT 10
        """
        
        retrieved_nodes = []
        try:
            with driver.session() as session:
                result = session.run(cypher_query, query_text=query)
                records = list(result)
                
                for record in records:
                    node_id = record["id"]
                    labels = record["labels"]
                    properties = record["properties"]
                    score = record["score"]
                    
                    # Create a GraphNode
                    node = GraphNode(
                        id=str(node_id),
                        labels=labels,
                        properties=properties,
                        score=float(score)
                    )
                    retrieved_nodes.append(node)
                    
        except Exception as e:
            print(f"CypherRetrievalStrategy Error during query execution: {e}")
            
        return retrieved_nodes

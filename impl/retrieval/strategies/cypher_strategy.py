from typing import List, Any
from core.interfaces import RetrievalStrategy, GraphNode

class CypherRetrievalStrategy(RetrievalStrategy):
    """
    Retrieves nodes from Neo4j using a specific Cypher query.
    This provides high precision based on structured relationships or keyword matching.
    """
    
    def retrieve(self, query: str, driver: Any) -> List[GraphNode]:
        if not driver:
            print("CypherRetrievalStrategy: No Neo4j driver provided.")
            return []
            
        cypher_query = """
        MATCH (n)
        WHERE n.name IS NOT NULL AND (
            toLower($query_text) CONTAINS toLower(n.name) OR
            (n:Abstraction AND ($query_text CONTAINS 'parallel' OR $query_text CONTAINS 'graph' OR $query_text CONTAINS 'ligra'))
        )
        RETURN elementId(n) as element_id, labels(n) as labels, properties(n) as properties
        LIMIT 10
        """
        
        retrieved_nodes = []
        try:
            with driver.session() as session:
                result = session.run(cypher_query, query_text=query)
                records = list(result)
                
                for record in records:
                    # elementId is available in Neo4j 5+. Fallback to string representation of identity if needed, 
                    # but typically element_id is safest if present. If not, use 'name'.
                    node_id = record.get("element_id", record["properties"].get("name", "unknown_id"))
                    labels = record["labels"]
                    properties = record["properties"]
                    
                    # Create a GraphNode
                    node = GraphNode(
                        id=str(node_id),
                        labels=labels,
                        properties=properties,
                        score=1.0 # Default score
                    )
                    retrieved_nodes.append(node)
                    
        except Exception as e:
            print(f"CypherRetrievalStrategy Error during query execution: {e}")
            
        return retrieved_nodes

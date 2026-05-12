import os
from typing import List, Dict, Any
from neo4j import GraphDatabase
from dotenv import load_dotenv
from core.interfaces import Retriever

class Neo4jRetriever(Retriever):
    """
    A concrete implementation of Retriever that connects to a live Neo4j Knowledge Graph.
    Uses the official neo4j python driver to find relevant clusters of information for RAG.
    """
    def __init__(self, uri: str = None, user: str = None, password: str = None):
        load_dotenv()
        # # Fallback to env vars, then to defaults
        # self.uri = uri or os.getenv("NEO4J_URI", "neo4j://localhost:7687")
        # self.user = user or os.getenv("NEO4J_USER", "neo4j")
        # self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "8d8a8f52")
        self.password = password or os.getenv("NEO4J_PASSWORD", "k_MF8N4D-FMX3jR08x8EvJZLBjzf8q9x2h44KQpYIeE")
        
        print(f"Initializing Neo4jRetriever (connecting to {self.uri})")
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Verify connectivity
            self.driver.verify_connectivity()
        except Exception as e:
            print(f"Error: Failed to connect to Neo4j at {self.uri}. Details: {e}")
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()

    def retrieve(self, query: str) -> str:
        if not self.driver:
            return "Retriever Error: No Neo4j connection available. Ensure your credentials in .env are correct."

        query_lower = query.lower()
        
        # We'll use a simple keyword-based retrieval since we don't have embeddings here.
        # We look for nodes whose 'name' property is mentioned in the query.
        
        cypher_query = """
        MATCH (n)
        WHERE n.name IS NOT NULL AND (
            toLower($query_text) CONTAINS toLower(n.name) OR
            (n:Abstraction AND ($query_text CONTAINS 'parallel' OR $query_text CONTAINS 'graph' OR $query_text CONTAINS 'ligra'))
        )
        RETURN labels(n) as labels, properties(n) as properties
        LIMIT 10
        """
        
        context_lines = []
        try:
            with self.driver.session(database="8d8a8f52") as session:
                result = session.run(cypher_query, query_text=query)
                records = list(result)
                
                if not records:
                    return "Relevant snippet: Ensure OpenMP is used appropriately with #pragma omp parallel for syntax for loop parallelization."

                context_lines.append("Here is relevant graph knowledge (Abstractions and Algorithms) to use for your OpenMP code:")
                
                seen_names = set()
                for record in records:
                    labels = record["labels"]
                    props = record["properties"]
                    name = props.get('name', 'Unknown')
                    
                    if name in seen_names:
                        continue
                    seen_names.add(name)
                    
                    label_str = labels[0] if labels else "Graph Node"
                    desc = props.get('description', '')
                    signature = props.get('callback_signature', '')
                    complex_str = props.get('complexity', '')
                    
                    ctx = f"- [{label_str}] {name}: {desc}"
                    if signature:
                        ctx += f" Signature: `{signature}`"
                    if complex_str:
                        ctx += f" Complexity: {complex_str}"
                    context_lines.append(ctx)
                    
                context_lines.append("Remember to generate standard C/C++ OpenMP parallel code incorporating these structures where appropriate.")
        except Exception as e:
            return f"Retriever Error during query execution: {e}"

        return "\n".join(context_lines)

    def __del__(self):
        self.close()

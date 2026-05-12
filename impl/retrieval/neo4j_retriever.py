import os
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from dotenv import load_dotenv

from core.interfaces import Retriever, RetrievalStrategy, Pruner, Reranker, GraphNode
from impl.retrieval.strategies.cypher_strategy import CypherRetrievalStrategy
from impl.retrieval.strategies.hybrid_strategy import HybridRetrievalStrategy
from impl.retrieval.strategies.vector_strategy import VectorRetrievalStrategy
from impl.retrieval.pruners.flow_based_pruner import FlowBasedPruner

class Neo4jRetriever(Retriever):
    """
    A concrete implementation of Retriever that connects to a live Neo4j Knowledge Graph.
    Acts as an orchestrator for a Modular Hybrid Retrieval Pipeline.
    """
    def __init__(self, 
                 uri: str = None, 
                 user: str = None, 
                 password: str = None,
                 strategies: Optional[List[RetrievalStrategy]] = None,
                 pruners: Optional[List[Pruner]] = None,
                 reranker: Optional[Reranker] = None):
        load_dotenv()
        # Fallback to env vars, then to defaults
        self.uri = uri or os.getenv("NEO4J_URI", "your_neo4j_uri")
        self.user = user or os.getenv("NEO4J_USER", "your_user")
        self.password = password or os.getenv("NEO4J_PASSWORD", "your_password")
        
        self.strategies = strategies if strategies is not None else [
            HybridRetrievalStrategy(
                vector_strategy=VectorRetrievalStrategy(),
                cypher_strategy=CypherRetrievalStrategy()
            )
        ]
        self.pruners = pruners if pruners is not None else [
            FlowBasedPruner()
        ]
        self.reranker = reranker
        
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
            
        all_nodes: List[GraphNode] = []
        for strategy in self.strategies:
            nodes = strategy.retrieve(query, self.driver)
            all_nodes.extend(nodes)
            
        # merge & deduplicate
        unique_nodes_map = {}
        for node in all_nodes:
            if node.id not in unique_nodes_map:
                unique_nodes_map[node.id] = node
            # (Optional: Could merge scores here if overlapping)
        nodes = list(unique_nodes_map.values())
        
        if not nodes:
            return "Relevant snippet: Ensure OpenMP is used appropriately with #pragma omp parallel for syntax for loop parallelization."
            
        for pruner in self.pruners:
            nodes = pruner.prune(nodes, query, self.driver)
            
        if self.reranker:
            nodes = self.reranker.rerank(nodes, query)
            
        # format to context string
        context_lines = ["Here is relevant graph knowledge (Abstractions and Algorithms) to use for your OpenMP code:"]
        for node in nodes:
            label_str = node.labels[0] if node.labels else "Graph Node"
            name = node.properties.get('name', 'Unknown')
            desc = node.properties.get('description', '')
            signature = node.properties.get('callback_signature', '')
            complex_str = node.properties.get('complexity', '')
            
            ctx = f"- [{label_str}] {name}: {desc}"
            if signature:
                ctx += f" Signature: `{signature}`"
            if complex_str:
                ctx += f" Complexity: {complex_str}"
            context_lines.append(ctx)
            
        context_lines.append("Remember to generate standard C/C++ OpenMP parallel code incorporating these structures where appropriate.")
        
        return "\n".join(context_lines)

    def __del__(self):
        self.close()

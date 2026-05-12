from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class GraphNode:
    """
    Represents a node retrieved from the knowledge graph.
    """
    id: str
    labels: List[str]
    properties: Dict[str, Any]
    score: float = 1.0
    retrieval_metadata: Dict[str, Any] = field(default_factory=dict)

class GenerationModel(ABC):
    """
    Interface for the SLMs used for code generation.
    """
    @abstractmethod
    def generate(self, prompt: str, context: str) -> str:
        """
        Generate code given a prompt and retrieved context.
        :param prompt: The original task prompt.
        :param context: The context retrieved from the knowledge graph.
        :return: The generated code.
        """
        pass

class RetrievalModel(ABC):
    """
    Interface for models that process queries before retrieval (e.g., query expansion, Cypher generation).
    """
    @abstractmethod
    def process_query(self, query: str) -> str:
        """
        Process the user query into a format suitable for the retriever.
        :param query: The raw user prompt or query.
        :return: A processed query string (e.g., Cypher or keyword-rich query).
        """
        pass

class Retriever(ABC):
    """
    Interface for retrieving external knowledge (e.g., from Neo4j knowledge graph).
    """
    @abstractmethod
    def retrieve(self, query: str) -> str:
        """
        Retrieve relevant information based on the query.
        :param query: The search query, often derived from the prompt or task description.
        :return: Context as a formatted string.
        """
        pass

class RetrievalStrategy(ABC):
    """
    Interface for a specific retrieval strategy (e.g., Vector, Cypher).
    """
    @abstractmethod
    def retrieve(self, query: str, driver: Any) -> List[GraphNode]:
        """
        Retrieve nodes using this strategy.
        :param query: The search query.
        :param driver: The database driver/connection.
        :return: A list of retrieved GraphNodes.
        """
        pass

class Pruner(ABC):
    """
    Interface for pruning/filtering retrieved nodes.
    """
    @abstractmethod
    def prune(self, nodes: List[GraphNode], query: str, driver: Any = None) -> List[GraphNode]:
        """
        Prune a list of nodes based on a specific criteria.
        :param nodes: The retrieved nodes.
        :param query: The original search query.
        :return: A pruned list of GraphNodes.
        """
        pass

class Reranker(ABC):
    """
    Interface for reranking retrieved nodes.
    """
    @abstractmethod
    def rerank(self, nodes: List[GraphNode], query: str) -> List[GraphNode]:
        """
        Rerank a list of nodes based on their relevance to the query.
        :param nodes: The retrieved nodes.
        :param query: The original search query.
        :return: A reranked list of GraphNodes.
        """
        pass

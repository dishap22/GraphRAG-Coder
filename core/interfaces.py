from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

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

from abc import ABC, abstractmethod
from typing import List, Dict, Any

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

class BenchmarkAdapter(ABC):
    """
    Interface for loading benchmark problems (e.g., ParEval).
    """
    @abstractmethod
    def get_tasks(self) -> List[Dict[str, Any]]:
        """
        Retrieve a list of tasks/problems to evaluate.
        Each task should ideally have an 'id' and a 'prompt'.
        :return: A list of task dictionaries.
        """
        pass

class TestingFramework(ABC):
    """
    Interface for compiling, executing, and evaluating the generated code.
    """
    @abstractmethod
    def test(self, prompt: str, code: str, problem_id: str) -> Dict[str, Any]:
        """
        Execute the code against the given problem's test cases.
        :param prompt: The original task prompt.
        :param code: The generated source code.
        :param problem_id: The ID of the problem to test against.
        :return: A dictionary containing the test results (e.g., {'passed': True, 'error': None}).
        """
        pass

class Benchmark(ABC):
    """
    Interface for evaluating generated code on a set of benchmark problems.
    """
    @abstractmethod
    def evaluate(self, model: "GenerationModel", testing_framework: "TestingFramework") -> Dict[str, Any]:
        """
        Evaluate a generation model using a specific testing framework.
        :param model: The code generation model to evaluate.
        :param testing_framework: The testing framework used to compile and test the generated code.
        :return: A dictionary containing evaluation metrics.
        """
        pass

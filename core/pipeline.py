from typing import Optional, Dict, Any, List
from .interfaces import GenerationModel, Retriever, RetrievalModel

class Pipeline:
    """
    Orchestrates the GraphRAG-Coder flow:
    1. Receive prompt.
    2. Query Knowledge Graph (Retriever) for context.
    3. Generate code (GenerationModel).
    4. Test and Evaluate (TestingFramework).
    """
    def __init__(
        self,
        model: GenerationModel,
        retriever: Optional[Retriever] = None,
        retrieval_model: Optional[RetrievalModel] = None
    ):
        self.model = model
        self.retriever = retriever
        self.retrieval_model = retrieval_model

    def run_interactive(self, prompt: str) -> str:
        """
        Runs the pipeline in interactive mode for a single prompt.
        """
        context = ""
        if self.retriever:
            print("Retrieving context from Knowledge Graph...")
            processed_query = prompt
            if self.retrieval_model:
                processed_query = self.retrieval_model.process_query(prompt)
            context = self.retriever.retrieve(processed_query)

        print("Generating code...")
        code = self.model.generate(prompt=prompt, context=context if context else None)
        return code

    def run_eval(self, benchmark: Any, use_rag: bool = True) -> List[Dict[str, Any]]:
        """
        Runs the pipeline over a benchmark dataset for evaluation.
        """
        pass

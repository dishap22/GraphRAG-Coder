from typing import Optional, Dict, Any, List
from .interfaces import GenerationModel, Retriever, BenchmarkAdapter, TestingFramework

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
        retriever: Retriever,
        tester: Optional[TestingFramework] = None
    ):
        self.model = model
        self.retriever = retriever
        self.tester = tester

    def run_interactive(self, prompt: str) -> str:
        """
        Runs the pipeline in interactive mode for a single prompt.
        """
        print(f"Retrieving context for prompt: {prompt}")
        context = self.retriever.retrieve(prompt)
        print(f"Retrieved context length: {len(context)}")
        
        print("Generating code...")
        code = self.model.generate(prompt=prompt, context=context)
        return code

    def run_eval(self, benchmark: BenchmarkAdapter, use_rag: bool = True) -> List[Dict[str, Any]]:
        """
        Runs the pipeline over a benchmark dataset for evaluation.
        Requires self.tester to be configured.
        :param benchmark: The benchmark adapter to load tasks from.
        :param use_rag: Whether to query the retriever for context.
        """
        if not self.tester:
            raise ValueError("TestingFramework is required to run evaluation.")

        tasks = benchmark.get_tasks()
        results = []

        print(f"Starting evaluation on {len(tasks)} tasks.")
        for task in tasks:
            task_id = task.get('id', 'unknown')
            prompt = task.get('prompt', '')
            
            print(f"Evaluating task {task_id}...")
            
            context = ""
            if use_rag:
                context = self.retriever.retrieve(prompt)
                
            code = self.model.generate(prompt=prompt, context=context)
            
            test_result = self.tester.test(code, task_id)
            
            results.append({
                'task_id': task_id,
                'prompt': prompt,
                'generated_code': code,
                'test_result': test_result
            })

        print("Evaluation complete.")
        return results

import os
from pathlib import Path
from typing import List, Dict, Any
from core.interfaces import BenchmarkAdapter

class ParEvalAdapter(BenchmarkAdapter):
    """
    Adapter for the ParEval benchmark, focusing on graph-related parallel algorithm problems.
    """
    def __init__(self, raw_data_path: str = "data/ParEval/prompts/raw/graph"):
        self.raw_data_path = raw_data_path
        print(f"Initialized ParEvalAdapter with raw dataset path: {self.raw_data_path}")

    def get_tasks(self) -> List[Dict[str, Any]]:
        """
        Loads and returns the tasks dynamically from the raw dataset directories.
        Currently focuses on extracting OpenMP ('omp') graph prompts.
        """
        base_dir = Path(self.raw_data_path)
        if not base_dir.exists():
             print(f"Warning: Benchmark data directory not found at {self.raw_data_path}. Please clone the ParEval repository into data/ParEval.")
             return []

        dataset = []

        # Iterate through each problem directory in the graph benchmark
        for problem_dir in base_dir.iterdir():
            if problem_dir.is_dir():
                problem_name = problem_dir.name
                
                # We are currently focusing only on OpenMP (omp) prompts
                omp_file = problem_dir / "omp"
                if omp_file.exists():
                    try:
                        with open(omp_file, "r", encoding="utf-8") as f:
                            prompt_content = f.read().strip()
                            
                        task_id = f"{problem_name}_omp"
                        
                        dataset.append({
                            "id": task_id,
                            "problem": problem_name,
                            "model": "omp",
                            "prompt": prompt_content
                        })
                    except Exception as e:
                        print(f"Error reading {omp_file}: {e}")
        
        # Sort the dataset by problem ID so it's deterministic
        dataset.sort(key=lambda x: x["id"])
        
        return dataset

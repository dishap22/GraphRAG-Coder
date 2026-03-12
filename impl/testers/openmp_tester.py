import os
import sys
import json
import tempfile
import subprocess
from typing import Dict, Any
from core.interfaces import TestingFramework

class OpenMPTester(TestingFramework):
    """
    Tester component that executes OpenMP C++ code and parses the results
    by delegating to the official ParEval evaluation framework.
    """
    def __init__(self, pareval_drivers_dir: str = "data/ParEval/drivers"):
        self.pareval_drivers_dir = os.path.abspath(pareval_drivers_dir)
        print(f"Initialized OpenMPTester targeting ParEval drivers at: {self.pareval_drivers_dir}")

    def test(self, prompt: str, code: str, problem_id: str) -> Dict[str, Any]:
        """
        Executes the OpenMP code against the dataset test cases using ParEval's run-all.py.
        """
        print(f"Running tests for {problem_id} using OpenMPTester via ParEval...")

        # problem_id typically looks like "bfs_omp", extract base problem
        problem_name = problem_id.replace("_omp", "")

        # Format input for run-all.py
        pareval_input = [{
            "name": problem_name,
            "language": "cpp",
            "parallelism_model": "omp",
            "problem_type": "graph",
            "prompt": prompt,
            "outputs": [code]
        }]

        with tempfile.TemporaryDirectory() as tmpdir:
            in_json = os.path.join(tmpdir, "in.json")
            out_json = os.path.join(tmpdir, "out.json")

            with open(in_json, "w") as f:
                json.dump(pareval_input, f)

            run_all_script = os.path.join(self.pareval_drivers_dir, "run-all.py")
            cmd = [
                sys.executable, run_all_script, 
                in_json, 
                "-o", out_json, 
                "--include-models", "omp",
                "--hide-progress",
                "--scratch-dir", tmpdir,
                "--yes-to-all"
            ]

            try:
                # Run the pareval driver inside its directory so it finds its config jsons
                result = subprocess.run(
                    cmd, 
                    cwd=self.pareval_drivers_dir,
                    capture_output=True, 
                    text=True, 
                    check=False
                )
            except Exception as e:
                return {"passed": False, "error": f"Failed to run ParEval script: {e}"}

            if not os.path.exists(out_json):
                return {
                    "passed": False, 
                    "error": "ParEval script failed to produce output JSON", 
                    "stdout": result.stdout,
                    "stderr": result.stderr
                }

            with open(out_json, "r") as f:
                pareval_output = json.load(f)

            if len(pareval_output) == 0 or len(pareval_output[0].get("outputs", [])) == 0:
                return {"passed": False, "error": "ParEval output empty or malformed"}

            output_stats = pareval_output[0]["outputs"][0]
            if isinstance(output_stats, str):
                return {"passed": False, "error": "ParEval evaluate failed internally; outputs not populated with dict"}

            did_build = output_stats.get("did_build", False)
            is_valid = output_stats.get("is_valid", False)
            runtime = output_stats.get("runtime", None)

            return {
                "passed": is_valid,
                "error": None if is_valid else "Build failed" if not did_build else "Validation failed",
                "metrics": {
                    "did_build": did_build,
                    "execution_time_ms": runtime * 1000 if runtime is not None else -1
                },
                "stdout": result.stdout,
                "stderr": result.stderr
            }

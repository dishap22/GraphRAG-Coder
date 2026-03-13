import time
from typing import List, Dict, Any
from core.interfaces import Benchmark, BenchmarkAdapter, GenerationModel, TestingFramework

class OpenMPBenchmark(Benchmark):
    """
    Benchmark class that aggregates tasks from adapters (like ParEvalAdapter),
    evaluates a generation model against them using a testing framework,
    and returns comprehensive metrics.
    """
    def __init__(self, adapters: List[BenchmarkAdapter]):
        """
        :param adapters: List of instantiated adapters to pull benchmark tasks from.
        """
        self.adapters = adapters
        print(f"Initialized OpenMPBenchmark with {len(adapters)} adapters.")

    def evaluate(self, model: GenerationModel, testing_framework: TestingFramework) -> Dict[str, Any]:
        """
        Iterates over all defined problems across all assigned adapters.
        Generates code for each problem, tests it, and accumulates summary statistics & metrics.
        """
        tasks = []
        for adapter in self.adapters:
            tasks.extend(adapter.get_tasks())

        total_problems = len(tasks)
        if total_problems == 0:
            print("No tasks found to evaluate.")
            return {"total_problems": 0}

        results = []
        successful_generations = 0
        passed_tests = 0
        failed_tests = 0
        compilation_errors = 0
        execution_times = []

        print(f"Starting evaluation of {total_problems} tasks.")

        for i, task in enumerate(tasks):
            task_id = task.get("id", f"task_{i}")
            prompt = task.get("prompt", "")

            print(f"[{i+1}/{total_problems}] Evaluating Task: {task_id}")

            # 1. Generation
            try:
                # Assuming context is handled outside or inside model generation.
                # If we need graph rag context, GenerationModel should ideally handle retrieving it or we supply it.
                # Assuming empty context for now or model handles it via retriever internally.
                code = model.generate(prompt=prompt, context="")
                successful_generations += 1
            except Exception as e:
                print(f"Task {task_id} failed during code generation: {e}")
                results.append({
                    "task_id": task_id,
                    "prompt": prompt,
                    "status": "Generation Error",
                    "error": str(e)
                })
                # If generation fails, we can't test. Move to next.
                continue

            # 2. Testing
            try:
                # `test_result` is expected to return something like:
                # {"passed": bool, "error": str, "compilation_error": bool, "execution_time": float}
                start_time = time.time()
                test_result = testing_framework.test(prompt=prompt, code=code, problem_id=task_id)
                actual_execution_time = time.time() - start_time

                # Check execution time provided by the testing framework, fallback to the measured external time
                exec_time = test_result.get("execution_time", actual_execution_time)

                passed = test_result.get("passed", False)
                if passed:
                    passed_tests += 1
                    execution_times.append(exec_time)
                else:
                    failed_tests += 1
                    if test_result.get("compilation_error", False) or "error" in test_result and "compile" in str(test_result["error"]).lower():
                        compilation_errors += 1

                results.append({
                    "task_id": task_id,
                    "prompt": prompt,
                    "code": code,
                    "test_result": test_result,
                    "status": "Passed" if passed else "Failed"
                })
            except Exception as e:
                print(f"Task {task_id} failed during testing: {e}")
                failed_tests += 1
                results.append({
                    "task_id": task_id,
                    "prompt": prompt,
                    "code": code,
                    "status": "Testing Runtime Error",
                    "error": str(e)
                })

        # Calculate summary metrics
        metrics = {
            "total_problems": total_problems,
            "successful_generations": successful_generations,
            "passed_tests": passed_tests,
            "failed_tests": failed_tests,
            "compilation_errors": compilation_errors,
            "pass_rate": (passed_tests / total_problems) if total_problems > 0 else 0.0,
            "generation_success_rate": (successful_generations / total_problems) if total_problems > 0 else 0.0,
            "detailed_results": results
        }

        if execution_times:
            metrics["average_execution_time"] = sum(execution_times) / len(execution_times)
            metrics["min_execution_time"] = min(execution_times)
            metrics["max_execution_time"] = max(execution_times)
        else:
            metrics["average_execution_time"] = 0.0
            metrics["min_execution_time"] = 0.0
            metrics["max_execution_time"] = 0.0

        print(f"Evaluation complete. Pass Rate: {metrics['pass_rate']:.2%}")
        return metrics

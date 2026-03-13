import os
import subprocess
import tempfile
import time
from typing import Dict, Any
from core.interfaces import TestingFramework

class OpenMPTester(TestingFramework):
    """
    Tests OpenMP C/C++ code by compiling it with GCC and executing the binary.
    """
    def __init__(self, compiler: str = "gcc", timeout_seconds: float = 10.0):
        """
        :param compiler: The compiler to use, e.g., 'gcc' or 'g++'.
        :param timeout_seconds: Maximum time allowed for code execution.
        """
        self.compiler = compiler
        self.timeout_seconds = timeout_seconds

    def test(self, prompt: str, code: str, problem_id: str) -> Dict[str, Any]:
        """
        Compiles the generated C/C++ OpenMP code and runs it.
        Checks for compilation errors, execution timeouts, and runtime errors.
        """
        # Create a temporary directory to hold the source and executable
        with tempfile.TemporaryDirectory() as temp_dir:
            file_extension = ".cpp" if self.compiler in ["g++", "clang++"] else ".c"
            source_file = os.path.join(temp_dir, f"solution_{problem_id}{file_extension}")
            executable = os.path.join(temp_dir, f"solution_{problem_id}.out")

            # Write the generated code to the temporary file
            with open(source_file, "w", encoding="utf-8") as f:
                f.write(code)

            # Compile the code
            compile_cmd = [self.compiler, "-fopenmp", "-o", executable, source_file, "-lm"]
            try:
                compilation_process = subprocess.run(
                    compile_cmd,
                    capture_output=True,
                    text=True,
                    timeout=10.0  # Safe timeout for compilation itself
                )

                if compilation_process.returncode != 0:
                    return {
                        "passed": False,
                        "compilation_error": True,
                        "error": f"Compilation failed:\n{compilation_process.stderr}",
                        "execution_time": 0.0
                    }
            except subprocess.TimeoutExpired:
                 return {
                    "passed": False,
                    "compilation_error": True,
                    "error": "Compilation timed out.",
                    "execution_time": 0.0
                }
            except Exception as e:
                return {
                    "passed": False,
                    "compilation_error": True,
                    "error": f"Compilation Error: {e}",
                    "execution_time": 0.0
                }

            # Execute the compiled binary
            start_time = time.time()
            try:
                execution_process = subprocess.run(
                    [executable],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds
                )
                execution_time = time.time() - start_time

                # We usually assume standard benchmarking problems either print specific
                # success tokens or exit with code 0 on success. Let's assume exit code 0
                # defines success for now, unless specific output checks are necessary.
                if execution_process.returncode == 0:
                    return {
                        "passed": True,
                        "compilation_error": False,
                        "error": None,
                        "output": execution_process.stdout,
                        "execution_time": execution_time
                    }
                else:
                    return {
                        "passed": False,
                        "compilation_error": False,
                        "error": f"Runtime failed with exit code {execution_process.returncode}:\n{execution_process.stderr}",
                        "output": execution_process.stdout,
                        "execution_time": execution_time
                    }

            except subprocess.TimeoutExpired:
                 return {
                    "passed": False,
                    "compilation_error": False,
                    "error": f"Execution timed out after {self.timeout_seconds} seconds.",
                    "execution_time": self.timeout_seconds
                }
            except Exception as e:
                execution_time = time.time() - start_time
                return {
                    "passed": False,
                    "compilation_error": False,
                    "error": f"Execution error: {e}",
                    "execution_time": execution_time
                }

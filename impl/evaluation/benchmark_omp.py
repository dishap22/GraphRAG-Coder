import os
import sys
from typing import Optional, Dict, Any, List

from impl.evaluation.utils import (setup_logger, discover_problems, compile_source, run_binary, validate_output, compute_metrics, estimate_hardware_utilization,
    aggregate_results, parse_harness_output, clean, build_prompt_from_stub, extract_function_body, parse_matrix_from_string, save_generated_kernel, ProblemInfo,
    run_generic_suite
)

# Default Constants (overridable via run_suite parameters)
COMPILER = "g++"
COMPILE_FLAGS = ["-fopenmp", "-pthread", "-O3", "-std=c++17"]
NUM_ITERATIONS = 10
TIMEOUT_SECONDS = 30
MAX_RETRIES = 5    # Self-correction: max re-prompts to HPCCoder
MATRIX_SIZE = 512  # Default NxN adjacency matrix size for benchmarking

# Test harness generation
def generate_omp_harness(problem: ProblemInfo, implementation: str,
                         N: int = MATRIX_SIZE,
                         num_iterations: int = NUM_ITERATIONS,
                         matrix_data: Optional[List[int]] = None) -> str:
    """
    Generate a complete C++ test harness for an OpenMP kernel.

    The harness:
    1. Includes necessary headers
    2. Embeds the implementation
    3. Creates deterministic test data (adjacency matrix)
    4. Runs a warm-up iteration
    5. Times num_iterations runs with omp_get_wtime()
    6. Prints results in parseable TIME:/RESULT: format

    Args:
        problem: Problem metadata (function name, signature, etc.).
        implementation: The generated function body code.
        N: Size of the adjacency matrix for benchmarking.
        num_iterations: Number of timed iterations to run.

    Returns:
        Complete C++ source code as a string.
    """
    func_name = problem.func_name

    # Determine the function call and result handling based on function signature
    call_code, result_decl, result_print = _generate_call_code(problem, N)

    if matrix_data:
        matrix_init_code = f"    int data[] = {{{', '.join(map(str, matrix_data))}}};\n    for (size_t i = 0; i < N * N; i++) A[i] = data[i];"
    else:
        matrix_init_code = """    // Seed-based sparse graph: ~10% edge density
    for (size_t i = 0; i < N; i++) {
        for (size_t j = i + 1; j < N; j++) {
            if (rand() % 10 == 0) {
                A[i * N + j] = 1;
                A[j * N + i] = 1;  // undirected
            }
        }
    }"""

    harness = f"""\
#include <iostream>
#include <vector>
#include <queue>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <omp.h>
#include <stdexcept>

using namespace std;

// ============================================================
// Generated kernel implementation
// ============================================================
{implementation}

// ============================================================
// Test harness
// ============================================================
int main() {{
    const size_t N = {N};

    // Create deterministic adjacency matrix
    srand(42);
    std::vector<int> A(N * N, 0);

{matrix_init_code}

    {result_decl}

    // Warm-up run
    {call_code}

    // Timed iterations
    for (int iter = 0; iter < {num_iterations}; iter++) {{
        double t_start = omp_get_wtime();
        {call_code}
        double t_end = omp_get_wtime();
        std::cout << "TIME:" << (t_end - t_start) << std::endl;
    }}

    // Print final result for validation
    {result_print}

    return 0;
}}
"""
    return harness


def _generate_call_code(problem: ProblemInfo, N: int):
    """
    Generate the function call code, result declaration, and print statement
    based on the problem's function signature.

    Returns:
        Tuple of (call_code, result_decl, result_print).
    """
    func_name = problem.func_name
    sig = problem.signature

    # Parse parameters from signature to determine call pattern
    if "source" in sig and "dest" in sig:
        # shortestPathLength(A, N, source, dest) -> int
        call_code = f"result = {func_name}(A, N, 0, static_cast<int>(N - 1));"
        result_decl = "int result = 0;"
        result_print = 'std::cout << "RESULT:" << result << std::endl;'
    elif "int" in sig.split("(")[0] and "void" not in sig.split("(")[0]:
        # Functions returning int: edgeCount(A, N), componentCount(A, N), etc.
        call_code = f"result = {func_name}(A, N);"
        result_decl = "int result = 0;"
        result_print = 'std::cout << "RESULT:" << result << std::endl;'
    else:
        # void functions with output parameter (shouldn't happen for OpenMP stubs, but handle gracefully)
        call_code = f"{func_name}(A, N);"
        result_decl = "// void function — no result variable"
        result_print = 'std::cout << "RESULT:void" << std::endl;'

    return call_code, result_decl, result_print


# Suite entry point (called by BenchmarkRunner)
def run_suite(
    evals_dir: str,
    model,
    logger,
    hardware_spec: Dict[str, Any],
    retriever=None,
    retrieval_model=None,
    use_rag: bool = True,
    impl_dir: Optional[str] = None,
    output_csv: str = "impl/evaluation/summary_report_omp.csv",
    matrix_size: int = MATRIX_SIZE,
    num_iterations: int = NUM_ITERATIONS,
    timeout_seconds: int = TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES,
    compiler: str = COMPILER,
    compile_flags: Optional[List[str]] = None,
    save_generated_code: bool = True,
    generated_code_dir: str = "impl/evaluation/results/generated",
    filter_problems: Optional[List[str]] = None,
    append_results: bool = False,
) -> List[Dict[str, Any]]:
    """
    Run the full OpenMP benchmark suite programmatically.
    """
    logger.info("=" * 60)
    logger.info("OpenMP Kernel Benchmarking Engine")
    logger.info("=" * 60)

    if compile_flags is None:
        compile_flags = COMPILE_FLAGS

    return run_generic_suite(
        paradigm="openmp",
        ext=".cpp",
        generate_harness_fn=generate_omp_harness,
        evals_dir=evals_dir,
        model=model,
        logger=logger,
        hardware_spec=hardware_spec,
        retriever=retriever,
        retrieval_model=retrieval_model,
        use_rag=use_rag,
        impl_dir=impl_dir,
        output_csv=output_csv,
        matrix_size=matrix_size,
        num_iterations=num_iterations,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        compiler=compiler,
        compile_flags=compile_flags,
        save_generated_code=save_generated_code,
        generated_code_dir=generated_code_dir,
        filter_problems=filter_problems,
        append_results=append_results,
    )

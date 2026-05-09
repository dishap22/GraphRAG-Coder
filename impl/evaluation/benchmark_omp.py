import os
import sys
from typing import Optional, Dict, Any, List

from impl.evaluation.utils import (setup_logger, discover_problems, compile_source, run_binary, validate_output, compute_metrics, estimate_hardware_utilization,
    aggregate_results, parse_harness_output, clean, build_prompt_from_stub, extract_function_body, parse_matrix_from_string, save_generated_kernel, ProblemInfo,
)

# Default Constants (overridable via run_suite parameters)
COMPILER = "g++"
COMPILE_FLAGS = ["-fopenmp", "-O3", "-std=c++17"]
NUM_ITERATIONS = 10
TIMEOUT_SECONDS = 30
MAX_RETRIES = 5    # Self-correction: max re-prompts to HPCCoder
MATRIX_SIZE = 512  # Default NxN adjacency matrix size for benchmarking

# HPCCoder integration
def get_model():
    """
    Instantiate the HPCCoder model for code generation.

    Returns:
        HPCCoder instance, or None if model loading fails.
    """
    try:
        from impl.models.hpc_coder import HPCCoder
        model = HPCCoder()
        return model
    except Exception as e:
        logging_fallback = setup_logger("benchmark_omp")
        logging_fallback.error(f"Failed to load HPCCoder model: {e}")
        return None


def generate_implementation(model, problem: ProblemInfo, logger,
                            context: Optional[str] = None) -> str:
    """
    Use HPCCoder to generate a kernel implementation from the eval stub.

    Args:
        model: HPCCoder instance.
        problem: Parsed problem metadata.
        logger: Logger instance.
        context: Optional RAG context from knowledge graph.

    Returns:
        Generated function code string.
    """
    prompt = build_prompt_from_stub(problem)
    logger.info(f"  Prompting HPCCoder for '{problem.name}' implementation...")

    generated = model.generate(prompt=prompt, context=context)
    # Extract just the target function
    func_code = extract_function_body(generated, problem.func_name)
    logger.debug(f"  Generated code:\n{func_code[:200]}...")
    return func_code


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

    harness = f"""\
#include <iostream>
#include <vector>
#include <queue>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <omp.h>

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
    if ({'true' if matrix_data else 'false'}) {{
        int data[] = {{{', '.join(map(str, matrix_data)) if matrix_data else ''}}};
        for (size_t i = 0; i < N * N; i++) A[i] = data[i];
    }} else {{
        // Seed-based sparse graph: ~10% edge density
        for (size_t i = 0; i < N; i++) {{
            for (size_t j = i + 1; j < N; j++) {{
                if (rand() % 10 == 0) {{
                    A[i * N + j] = 1;
                    A[j * N + i] = 1;  // undirected
                }}
            }}
        }}
    }}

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


# Benchmark pipeline for a single problem
def benchmark_problem(
    problem: ProblemInfo,
    implementation: str,
    work_dir: str,
    logger,
    compiler: str = COMPILER,
    compile_flags: Optional[List[str]] = None,
    timeout: int = TIMEOUT_SECONDS,
    matrix_size: int = MATRIX_SIZE,
    num_iterations: int = NUM_ITERATIONS,
) -> Dict[str, Any]:
    """
    Full benchmark pipeline for one OpenMP problem:
    compile → run → validate → collect metrics.

    Args:
        problem: Problem metadata.
        implementation: Generated function code.
        work_dir: Working directory for temp files.
        logger: Logger instance.
        compiler: Compiler command (default: g++).
        compile_flags: Compiler flags (default: module-level COMPILE_FLAGS).
        timeout: Timeout in seconds for compile/run.
        matrix_size: NxN adjacency matrix dimension.
        num_iterations: Number of timed iterations.

    Returns:
        Result dict with all metric columns.
    """
    if compile_flags is None:
        compile_flags = COMPILE_FLAGS

    result = {
        "Problem_Name": problem.name,
        "Pass@1": 0,
        "Cycles_to_Success": 0,
        "Mean_Time": 0.0,
        "Std_Dev": 0.0,
        "Speedup_Ratio": "N/A",
        "Hardware_Utilization": "N/A",
        "Status": "Unknown",
    }

    # Generate harness
    harness_code = generate_omp_harness(
        problem, implementation, N=matrix_size, num_iterations=num_iterations
    )
    source_path = os.path.join(work_dir, f"harness_{problem.name}.cpp")
    binary_path = os.path.join(work_dir, f"harness_{problem.name}")

    with open(source_path, "w") as f:
        f.write(harness_code)

    # Compile
    logger.info(f"  Compiling {source_path}...")
    comp = compile_source(source_path, binary_path, compiler, compile_flags,
                          timeout=timeout)
    if not comp.success:
        logger.error(f"  Compile failed: {comp.stderr[:500]}")
        result["Status"] = "Compile Error"
        return result

    logger.info(f"  Compilation successful.")

    # Execute
    logger.info(f"  Running benchmark ({num_iterations} iterations)...")
    run = run_binary(binary_path, timeout=timeout)
    if run.timed_out:
        logger.warning(f"  Execution timed out after {timeout}s")
        result["Status"] = "Timeout"
        return result
    if not run.success:
        logger.error(f"  Runtime error (exit code {run.returncode}): {run.stderr[:500]}")
        result["Status"] = "Runtime Error"
        return result

    # Parse timing data and result
    times, actual_result = parse_harness_output(run.stdout)
    logger.info(f"  Got {len(times)} timing samples, result={actual_result}")


    # Validation with example data
    val_passed = False
    example_data, example_N = parse_matrix_from_string(problem.example_input)

    if example_data:
        logger.info(f"  Performing validation with example input (N={example_N})...")
        val_harness = generate_omp_harness(
            problem, implementation, N=example_N, num_iterations=1, matrix_data=example_data
        )
        val_source = os.path.join(work_dir, f"val_{problem.name}.cpp")
        val_bin = os.path.join(work_dir, f"val_{problem.name}")
        with open(val_source, "w") as f:
            f.write(val_harness)

        val_comp = compile_source(val_source, val_bin, compiler, compile_flags, timeout=timeout)
        if val_comp.success:
            val_run = run_binary(val_bin, timeout=timeout)
            if val_run.success:
                _, val_actual = parse_harness_output(val_run.stdout)
                val_passed = validate_output(val_actual, problem.example_output)
                if val_passed:
                    logger.info("  Validation PASSED.")
                else:
                    logger.warning(f"  Validation FAILED: got '{val_actual}', expected '{problem.example_output}'")
            else:
                logger.error(f"  Validation runtime error: {val_run.stderr[:200]}")
        else:
            logger.error(f"  Validation compile error: {val_comp.stderr[:200]}")
    else:
        logger.info("  No valid example input found. Falling back to non-zero result check.")
        val_passed = len(actual_result) > 0 and actual_result != "0"

    if not val_passed:
        result["Status"] = "Validation Error"
        return result

    # Benchmark Run (already executed above, results are in `times`)
    result["Status"] = "Success"

    # Compute metrics
    metrics = compute_metrics(times)
    result["Mean_Time"] = round(metrics["mean"], 9)
    result["Std_Dev"] = round(metrics["std_dev"], 9)
    result["Hardware_Utilization"] = estimate_hardware_utilization(
        problem.name, matrix_size, metrics["mean"], paradigm="openmp"
    )

    return result


# Self-correction loop
def benchmark_with_retries(
    problem: ProblemInfo,
    model,
    work_dir: str,
    logger,
    context: Optional[str] = None,
    impl_code: Optional[str] = None,
    max_retries: int = MAX_RETRIES,
    save_generated_code: bool = True,
    generated_code_dir: str = "impl/evaluation/results/generated",
    **kwargs,
) -> Dict[str, Any]:
    """
    Run the benchmark with self-correction: if the first attempt fails,
    re-prompt HPCCoder up to max_retries times.

    Args:
        problem: Problem metadata.
        model: HPCCoder instance (can be None if impl_code provided).
        work_dir: Working directory.
        logger: Logger.
        context: Optional RAG context.
        impl_code: Pre-written implementation (skips model generation).
        max_retries: Maximum number of retry attempts.
        **kwargs: Forwarded to benchmark_problem (compiler, compile_flags, etc.).

    Returns:
        Result dict with Pass@1 and Cycles_to_Success filled in.
    """
    for attempt in range(1, max_retries + 1):
        logger.info(f"  Attempt {attempt}/{max_retries}")

        # Get implementation
        if impl_code and attempt == 1:
            implementation = impl_code
        elif model:
            implementation = generate_implementation(
                model, problem, logger, context
            )
        else:
            logger.error("  No model and no pre-written implementation.")
            return {
                "Problem_Name": problem.name,
                "Pass@1": 0,
                "Cycles_to_Success": 0,
                "Mean_Time": 0.0,
                "Std_Dev": 0.0,
                "Speedup_Ratio": "N/A",
                "Hardware_Utilization": "N/A",
                "Status": "No Implementation",
            }

        # Save generated kernel for manual analysis (all attempts)
        if save_generated_code:
            save_generated_kernel(
                implementation, problem.name, generated_code_dir, "openmp", attempt=attempt
            )

        # Run benchmark
        result = benchmark_problem(problem, implementation, work_dir, logger,
                                   **kwargs)

        # Track self-correction metrics
        if result["Status"] == "Success":
            result["Pass@1"] = 1 if attempt == 1 else 0
            result["Cycles_to_Success"] = attempt
            return result

        logger.warning(f"  Attempt {attempt} failed: {result['Status']}")

    # All retries exhausted
    result["Cycles_to_Success"] = max_retries
    return result


# Suite entry point (called by BenchmarkRunner)
def run_suite(
    evals_dir: str,
    model,
    logger,
    retriever=None,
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
) -> List[Dict[str, Any]]:
    """
    Run the full OpenMP benchmark suite programmatically.

    This is the primary entry point used by the pipeline's eval mode.

    Args:
        evals_dir: Root directory containing eval problem stubs.
        model: HPCCoder instance (or None if impl_dir covers all problems).
        logger: Logger instance.
        retriever: Optional retriever for RAG context.
        use_rag: Whether to use RAG context (requires retriever).
        impl_dir: Optional directory with pre-written .cpp implementations.
        output_csv: Path for the output CSV report.
        matrix_size: NxN adjacency matrix size.
        num_iterations: Number of timed iterations per problem.
        timeout_seconds: Timeout for compile/run operations.
        max_retries: Maximum self-correction retries per problem.
        compiler: Compiler command.
        compile_flags: Compiler flags.

    Returns:
        List of result dicts, one per problem.
    """
    if compile_flags is None:
        compile_flags = COMPILE_FLAGS

    logger.info("=" * 60)
    logger.info("OpenMP Kernel Benchmarking Engine")
    logger.info("=" * 60)

    # Create working directory for build artifacts
    work_dir = os.path.join("impl", "evaluation", "_build_omp")
    os.makedirs(work_dir, exist_ok=True)

    # Discover problems
    logger.info(f"Discovering OpenMP problems in {evals_dir}/openmp/...")
    problems = discover_problems(evals_dir, "openmp")
    logger.info(f"Found {len(problems)} problems: {[p.name for p in problems]}")

    if not problems:
        logger.error("No OpenMP problems found.")
        return []

    # Load optional pre-written implementations
    impl_cache: Dict[str, str] = {}
    if impl_dir:
        logger.info(f"Loading implementations from {impl_dir}/...")
        for problem in problems:
            impl_path = os.path.join(impl_dir, f"{problem.name}.cpp")
            if os.path.isfile(impl_path):
                with open(impl_path, "r") as f:
                    impl_cache[problem.name] = f.read()
                logger.info(f"  Loaded implementation for '{problem.name}'")

    # Benchmark kwargs forwarded to benchmark_problem
    bm_kwargs = dict(
        compiler=compiler,
        compile_flags=compile_flags,
        timeout=timeout_seconds,
        matrix_size=matrix_size,
        num_iterations=num_iterations,
    )

    # Run benchmarks
    results = []
    for problem in problems:
        logger.info(f"\n{'─' * 50}")
        logger.info(f"Problem: {problem.name}")
        logger.info(f"  Function: {problem.func_name}")
        logger.info(f"  Signature: {problem.signature}")
        logger.info(f"{'─' * 50}")

        impl_code = impl_cache.get(problem.name)

        # Retrieve RAG context if enabled
        context = None
        if use_rag and retriever:
            prompt = build_prompt_from_stub(problem)
            logger.info("  Retrieving RAG context...")
            try:
                context = retriever.retrieve(prompt)
                logger.info(f"  Retrieved {len(context)} chars of context.")
            except Exception as e:
                logger.warning(f"  RAG retrieval failed: {e}")

        result = benchmark_with_retries(
            problem=problem,
            model=model,
            work_dir=work_dir,
            logger=logger,
            context=context,
            impl_code=impl_code,
            max_retries=max_retries,
            save_generated_code=save_generated_code,
            generated_code_dir=generated_code_dir,
            **bm_kwargs,
        )
        results.append(result)

        logger.info(
            f"  → {result['Status']} | "
            f"Pass@1={result['Pass@1']} | "
            f"Cycles={result['Cycles_to_Success']} | "
            f"Mean={result['Mean_Time']}s"
        )

    # Aggregate results
    logger.info(f"\nWriting results to {output_csv}...")
    aggregate_results(results, output_csv)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("OPENMP SUMMARY")
    logger.info("=" * 60)
    successes = sum(1 for r in results if r["Status"] == "Success")
    pass_at_1 = sum(1 for r in results if r["Pass@1"] == 1)
    logger.info(f"  Total problems: {len(results)}")
    logger.info(f"  Successes:      {successes}/{len(results)}")
    logger.info(f"  Pass@1:         {pass_at_1}/{len(results)}")

    # Clean up build artifacts
    logger.info(f"\nCleaning build artifacts in {work_dir}...")
    removed = clean(work_dir)
    logger.info(f"  Removed {removed} files.")

    logger.info("OpenMP suite done.")
    return results

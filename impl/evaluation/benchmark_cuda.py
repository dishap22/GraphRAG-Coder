import os
import re
import sys
import subprocess
from typing import Optional, Dict, Any, List

from impl.evaluation.utils import (setup_logger, discover_problems, compile_source, run_binary, validate_output, compute_metrics, estimate_hardware_utilization,
    aggregate_results, parse_harness_output, clean, build_prompt_from_stub, extract_function_body, parse_matrix_from_string, save_generated_kernel, ProblemInfo,)

# Default Constants (overridable via run_suite parameters)
COMPILER = "nvcc"
COMPILE_FLAGS = ["-O3", "-std=c++17"]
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
        logging_fallback = setup_logger("benchmark_cuda")
        logging_fallback.error(f"Failed to load HPCCoder model: {e}")
        return None


def generate_implementation(model, problem: ProblemInfo, logger,
                            context: Optional[str] = None) -> str:
    """
    Use HPCCoder to generate a CUDA kernel implementation from the eval stub.

    Args:
        model: HPCCoder instance.
        problem: Parsed problem metadata.
        logger: Logger instance.
        context: Optional RAG context from knowledge graph.

    Returns:
        Generated kernel code string.
    """
    prompt = build_prompt_from_stub(problem)
    logger.info(f"  Prompting HPCCoder for '{problem.name}' implementation...")

    generated = model.generate(prompt=prompt, context=context)
    # Extract just the target kernel function
    func_code = extract_function_body(generated, problem.func_name)
    logger.debug(f"  Generated code:\n{func_code[:200]}...")
    return func_code


def check_cuda_available(logger) -> bool:
    """
    Check if nvcc and a CUDA-capable GPU are available.

    Returns:
        True if CUDA toolchain is accessible.
    """
    # Check nvcc
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            version_line = result.stdout.strip().split("\n")[-1]
            logger.info(f"  CUDA compiler: {version_line}")
        else:
            logger.error("  nvcc found but returned an error.")
            return False
    except FileNotFoundError:
        logger.error("  nvcc not found. CUDA toolkit is not installed or not in PATH.")
        return False
    except Exception as e:
        logger.error(f"  Error checking nvcc: {e}")
        return False

    return True


# Test harness generation
def generate_cuda_harness(problem: ProblemInfo, implementation: str,
                          N: int = MATRIX_SIZE,
                          num_iterations: int = NUM_ITERATIONS,
                          matrix_data: Optional[List[int]] = None) -> str:
    """
    Generate a complete .cu test harness for a CUDA kernel.

    The harness:
    1. Includes CUDA runtime headers
    2. Embeds the __global__ kernel implementation
    3. Allocates device memory, copies test data
    4. Runs a warm-up kernel launch
    5. Times num_iterations runs with CUDA Events
    6. Calls cudaDeviceSynchronize() to prevent async timing errors
    7. Copies results back and prints in parseable format

    Args:
        problem: Problem metadata (function name, signature, etc.).
        implementation: The generated __global__ kernel code.
        N: Size of the adjacency matrix for benchmarking.
        num_iterations: Number of timed iterations to run.

    Returns:
        Complete .cu source code as a string.
    """
    func_name = problem.func_name

    # Generate device call, allocation, and result handling
    alloc_code, call_code, result_copy, result_print = _generate_cuda_call_code(
        problem, N
    )

    harness = f"""\
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================
// Generated CUDA kernel implementation
// ============================================================
{implementation}

// ============================================================
// Error checking macro
// ============================================================
#define CUDA_CHECK(call) do {{ \\
    cudaError_t err = call; \\
    if (err != cudaSuccess) {{ \\
        fprintf(stderr, "CUDA error at %s:%d: %s\\n", __FILE__, __LINE__, \\
                cudaGetErrorString(err)); \\
        exit(1); \\
    }} \\
}} while(0)

// ============================================================
// Test harness
// ============================================================
int main() {{
    const size_t N = {N};
    const size_t matrix_bytes = N * N * sizeof(int);

    // Create deterministic adjacency matrix on host
    srand(42);
    int *h_A = (int*)malloc(matrix_bytes);
    memset(h_A, 0, matrix_bytes);
    if ({'true' if matrix_data else 'false'}) {{
        int data[] = {{{', '.join(map(str, matrix_data)) if matrix_data else ''}}};
        for (size_t i = 0; i < N * N; i++) h_A[i] = data[i];
    }} else {{
        for (size_t i = 0; i < N; i++) {{
            for (size_t j = i + 1; j < N; j++) {{
                if (rand() % 10 == 0) {{
                    h_A[i * N + j] = 1;
                    h_A[j * N + i] = 1;  // undirected
                }}
            }}
        }}
    }}

    // Allocate device memory
    int *d_A;
    CUDA_CHECK(cudaMalloc(&d_A, matrix_bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, matrix_bytes, cudaMemcpyHostToDevice));

    {alloc_code}

    // Determine grid/block dimensions
    dim3 blockDim(16, 16);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (N + blockDim.y - 1) / blockDim.y);
    // 1D launch alternative for some kernels
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // Warm-up run
    {call_code}
    CUDA_CHECK(cudaDeviceSynchronize());

    // CUDA Events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Timed iterations
    for (int iter = 0; iter < {num_iterations}; iter++) {{
        CUDA_CHECK(cudaEventRecord(start));

        {call_code}

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        printf("TIME:%.9f\\n", milliseconds / 1000.0);  // Convert to seconds
    }}

    // Copy result back and print for validation
    {result_copy}
    {result_print}

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    free(h_A);

    return 0;
}}
"""
    return harness


def _generate_cuda_call_code(problem: ProblemInfo, N: int):
    """
    Generate CUDA-specific allocation, kernel call, result copy,
    and print code based on the kernel signature.

    Returns:
        Tuple of (alloc_code, call_code, result_copy, result_print).
    """
    func_name = problem.func_name
    sig = problem.signature

    if "source" in sig and "dest" in sig:
        # shortestPathLength(A, N, source, dest, pathLength)
        alloc_code = (
            "int h_result = 0;\n"
            "    int *d_result;\n"
            "    CUDA_CHECK(cudaMalloc(&d_result, sizeof(int)));\n"
            "    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(int)));"
        )
        call_code = (
            f"{func_name}<<<gridDim, blockDim>>>"
            f"(d_A, N, 0, (int)(N - 1), d_result);"
        )
        result_copy = (
            "CUDA_CHECK(cudaMemcpy(&h_result, d_result, sizeof(int), "
            "cudaMemcpyDeviceToHost));\n"
            "    CUDA_CHECK(cudaFree(d_result));"
        )
        result_print = 'printf("RESULT:%d\\n", h_result);'

    elif "numComponents" in sig or "numEdges" in sig or "maxDegree" in sig or "largestComponentSize" in sig:
        # Kernels with an output pointer parameter
        # Extract the output parameter name from the signature
        # e.g., "int *numComponents" → "numComponents"
        out_param_match = re.search(r'int\s*\*\s*(\w+)\s*\)', sig)
        out_param = out_param_match.group(1) if out_param_match else "d_result"

        alloc_code = (
            f"int h_result = 0;\n"
            f"    int *d_{out_param};\n"
            f"    CUDA_CHECK(cudaMalloc(&d_{out_param}, sizeof(int)));\n"
            f"    CUDA_CHECK(cudaMemset(d_{out_param}, 0, sizeof(int)));"
        )

        # Determine launch config: NxN grid vs N threads
        if "NxN grid" in problem.docstring:
            call_code = (
                f"CUDA_CHECK(cudaMemset(d_{out_param}, 0, sizeof(int)));\n"
                f"        {func_name}<<<gridDim, blockDim>>>"
                f"(d_A, N, d_{out_param});"
            )
        else:
            call_code = (
                f"CUDA_CHECK(cudaMemset(d_{out_param}, 0, sizeof(int)));\n"
                f"        {func_name}<<<blocksPerGrid, threadsPerBlock>>>"
                f"(d_A, N, d_{out_param});"
            )

        result_copy = (
            f"CUDA_CHECK(cudaMemcpy(&h_result, d_{out_param}, sizeof(int), "
            f"cudaMemcpyDeviceToHost));\n"
            f"    CUDA_CHECK(cudaFree(d_{out_param}));"
        )
        result_print = 'printf("RESULT:%d\\n", h_result);'

    else:
        # Generic fallback for unknown signatures
        alloc_code = (
            "int h_result = 0;\n"
            "    int *d_result;\n"
            "    CUDA_CHECK(cudaMalloc(&d_result, sizeof(int)));\n"
            "    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(int)));"
        )
        call_code = (
            f"{func_name}<<<gridDim, blockDim>>>(d_A, N, d_result);"
        )
        result_copy = (
            "CUDA_CHECK(cudaMemcpy(&h_result, d_result, sizeof(int), "
            "cudaMemcpyDeviceToHost));\n"
            "    CUDA_CHECK(cudaFree(d_result));"
        )
        result_print = 'printf("RESULT:%d\\n", h_result);'

    return alloc_code, call_code, result_copy, result_print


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
    Full benchmark pipeline for one CUDA problem:
    compile → run → validate → collect metrics.

    Args:
        problem: Problem metadata.
        implementation: Generated kernel code.
        work_dir: Working directory for temp files.
        logger: Logger instance.
        compiler: Compiler command (default: nvcc).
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
    harness_code = generate_cuda_harness(
        problem, implementation, N=matrix_size, num_iterations=num_iterations
    )
    source_path = os.path.join(work_dir, f"harness_{problem.name}.cu")
    binary_path = os.path.join(work_dir, f"harness_{problem.name}")

    with open(source_path, "w") as f:
        f.write(harness_code)

    # Compile with nvcc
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
        logger.error(
            f"  Runtime error (exit code {run.returncode}): "
            f"{run.stderr[:500]}"
        )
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
        val_harness = generate_cuda_harness(
            problem, implementation, N=example_N, num_iterations=1, matrix_data=example_data
        )
        val_source = os.path.join(work_dir, f"val_{problem.name}.cu")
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
        problem.name, matrix_size, metrics["mean"], paradigm="cuda"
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
    Run the CUDA benchmark with self-correction: if the first attempt fails,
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
                implementation, problem.name, generated_code_dir, "cuda", attempt=attempt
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
    output_csv: str = "impl/evaluation/summary_report_cuda.csv",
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
    Run the full CUDA benchmark suite programmatically.

    This is the primary entry point used by the pipeline's eval mode.

    Args:
        evals_dir: Root directory containing eval problem stubs.
        model: HPCCoder instance (or None if impl_dir covers all problems).
        logger: Logger instance.
        retriever: Optional retriever for RAG context.
        use_rag: Whether to use RAG context (requires retriever).
        impl_dir: Optional directory with pre-written .cu implementations.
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
    logger.info("CUDA Kernel Benchmarking Engine")
    logger.info("=" * 60)

    # Check CUDA availability
    if not check_cuda_available(logger):
        logger.error("CUDA is not available. Skipping CUDA suite.")
        logger.error(
            "Ensure the CUDA toolkit is installed and nvcc is in your PATH."
        )
        return []

    # Create working directory for build artifacts
    work_dir = os.path.join("impl", "evaluation", "_build_cuda")
    os.makedirs(work_dir, exist_ok=True)

    # Discover problems
    logger.info(f"Discovering CUDA problems in {evals_dir}/cuda/...")
    problems = discover_problems(evals_dir, "cuda")
    logger.info(f"Found {len(problems)} problems: {[p.name for p in problems]}")

    if not problems:
        logger.error("No CUDA problems found.")
        return []

    # Load optional pre-written implementations
    impl_cache: Dict[str, str] = {}
    if impl_dir:
        logger.info(f"Loading implementations from {impl_dir}/...")
        for problem in problems:
            impl_path = os.path.join(impl_dir, f"{problem.name}.cu")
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
    logger.info("CUDA SUMMARY")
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

    logger.info("CUDA suite done.")
    return results

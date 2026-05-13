import os
import re
import sys
import subprocess
from typing import Optional, Dict, Any, List

from impl.evaluation.utils import (setup_logger, discover_problems, compile_source, run_binary, validate_output, compute_metrics, estimate_hardware_utilization,
    aggregate_results, parse_harness_output, clean, build_prompt_from_stub, extract_function_body, parse_matrix_from_string, save_generated_kernel, ProblemInfo, run_generic_suite)

# Default Constants (overridable via run_suite parameters)
COMPILER = "nvcc"
COMPILE_FLAGS = ["-O3", "-std=c++17", "-allow-unsupported-compiler"]
NUM_ITERATIONS = 10
TIMEOUT_SECONDS = 30
MAX_RETRIES = 5    # Self-correction: max re-prompts to HPCCoder
MATRIX_SIZE = 512  # Default NxN adjacency matrix size for benchmarking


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
            capture_output=True, 
            encoding='utf-8', 
            errors='replace', 
            timeout=10
        )
        if result.returncode == 0:
            version_line = (result.stdout or "").strip().split("\n")[-1]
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

    if matrix_data:
        matrix_init_code = f"    int data[] = {{{', '.join(map(str, matrix_data))}}};\n    for (size_t i = 0; i < N * N; i++) h_A[i] = data[i];"
    else:
        matrix_init_code = """    for (size_t i = 0; i < N; i++) {
        for (size_t j = i + 1; j < N; j++) {
            if (rand() % 10 == 0) {
                h_A[i * N + j] = 1;
                h_A[j * N + i] = 1;  // undirected
            }
        }
    }"""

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

{matrix_init_code}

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
    output_csv: str = "impl/evaluation/summary_report_cuda.csv",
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
    Run the full CUDA benchmark suite programmatically.
    """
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

    if compile_flags is None:
        compile_flags = COMPILE_FLAGS

    return run_generic_suite(
        paradigm="cuda",
        ext=".cu",
        generate_harness_fn=generate_cuda_harness,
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

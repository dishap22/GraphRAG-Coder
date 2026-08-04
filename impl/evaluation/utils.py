"""
utils.py — Shared utilities for HPC benchmarking.

Provides logging, problem discovery, compilation, execution,
validation, metrics computation, CSV aggregation, and cleanup.
"""

import os
import re
import csv
import glob
import math
import sys
import logging
import subprocess
import statistics
import json
from typing import List, Dict, Any, Optional, Tuple, NamedTuple
from pathlib import Path


# Hardware Constants removed, they are now parsed from benchmark.config.yaml
class ProblemInfo(NamedTuple):
    """Metadata parsed from an eval stub file."""
    name: str
    path: str
    paradigm: str           # "openmp" or "cuda"
    signature: str          # The function signature line
    docstring: str          # The full docstring comment
    func_name: str          # Extracted function name
    example_input: str      # Raw example input string from docstring
    example_output: str     # Raw example output string from docstring


class CompileResult(NamedTuple):
    """Result of a compilation attempt."""
    success: bool
    returncode: int
    stdout: str
    stderr: str


class RunResult(NamedTuple):
    """Result of a binary execution."""
    success: bool
    stdout: str
    stderr: str
    elapsed: float          # Wall-clock time from subprocess (fallback)
    returncode: int
    timed_out: bool


def setup_logger(name: str, log_file: Optional[str] = None,
                 level: int = logging.INFO) -> logging.Logger:
    """
    Configure a logger with console and optional file output.
    Ensures UTF-8 encoding for both console and file output to avoid
    UnicodeEncodeError on Windows.

    Args:
        name: Logger name (typically the benchmark script name).
        log_file: Optional path to a log file.
        level: Logging level (default INFO).

    Returns:
        Configured logging.Logger instance.
    """
    # Ensure stdout/stderr handle UTF-8 if possible (essential for Windows)
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
            if hasattr(sys.stdout, 'reconfigure'):
                sys.stdout.reconfigure(encoding='utf-8')
        if sys.stderr.encoding and sys.stderr.encoding.lower() != 'utf-8':
            if hasattr(sys.stderr, 'reconfigure'):
                sys.stderr.reconfigure(encoding='utf-8')
    except (AttributeError, Exception):
        pass

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def discover_problems(evals_dir: str, paradigm: str) -> List[ProblemInfo]:
    """
    Auto-discover all problem stub files under evals_dir/<paradigm>/.

    Args:
        evals_dir: Root evals directory (e.g., "data/evals").
        paradigm: "openmp" or "cuda".

    Returns:
        List of ProblemInfo for each discovered problem file.
    """
    paradigm_dir = os.path.join(evals_dir, paradigm)
    if not os.path.isdir(paradigm_dir):
        raise FileNotFoundError(
            f"Paradigm directory not found: {paradigm_dir}"
        )

    problems = []
    for entry in sorted(os.listdir(paradigm_dir)):
        filepath = os.path.join(paradigm_dir, entry)
        # Skip directories and hidden files
        if os.path.isdir(filepath) or entry.startswith("."):
            continue
        try:
            info = parse_eval_file(filepath, paradigm)
            problems.append(info)
        except Exception as e:
            logging.warning(f"Skipping {filepath}: {e}")

    return problems


def parse_eval_file(filepath: str, paradigm: str) -> ProblemInfo:
    """
    Parse a single ParEval stub file to extract metadata.

    Expected format:
        /* <docstring with example input/output> */
        <function signature> {

    Args:
        filepath: Path to the eval stub file.
        paradigm: "openmp" or "cuda".

    Returns:
        ProblemInfo with extracted metadata.

    Raises:
        ValueError: If the file cannot be parsed.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    name = os.path.basename(filepath)

    # Extract docstring (/* ... */)
    doc_match = re.search(r"/\*(.*?)\*/", content, re.DOTALL)
    if not doc_match:
        raise ValueError(f"No docstring found in {filepath}")
    docstring = doc_match.group(1).strip()

    # Extract example input and output from docstring
    example_input = ""
    example_output = ""
    input_match = re.search(r"input:\s*(.+?)(?:\n|$)", docstring)
    output_match = re.search(r"output:\s*(.+?)(?:\n|$)", docstring)
    if input_match:
        example_input = input_match.group(1).strip()
    if output_match:
        example_output = output_match.group(1).strip()

    # Extract function signature — the last line containing the function def
    # Look for lines after the closing */
    after_doc = content[doc_match.end():].strip()
    # The signature is everything up to and including the opening {
    sig_match = re.match(r"(.+?\{)", after_doc, re.DOTALL)
    if not sig_match:
        raise ValueError(f"No function signature found in {filepath}")
    signature = sig_match.group(1).strip()

    # Extract function name from signature
    if paradigm == "cuda":
        # __global__ void funcName(...)
        func_match = re.search(r"void\s+(\w+)\s*\(", signature)
    else:
        # int/void funcName(...)
        func_match = re.search(r"(?:int|void|double|float|size_t)\s+(\w+)\s*\(", signature)

    if not func_match:
        raise ValueError(f"Cannot extract function name from: {signature}")
    func_name = func_match.group(1)

    return ProblemInfo(
        name=name,
        path=filepath,
        paradigm=paradigm,
        signature=signature,
        docstring=docstring,
        func_name=func_name,
        example_input=example_input,
        example_output=example_output,
    )


def compile_source(source_path: str, output_path: str,
                   compiler: str, flags: List[str],
                   timeout: int = 30) -> CompileResult:
    """
    Compile a source file using the specified compiler and flags.

    Args:
        source_path: Path to the source file (.cpp or .cu).
        output_path: Path for the output binary.
        compiler: Compiler command (e.g., "g++" or "nvcc").
        flags: List of compiler flags.
        timeout: Compilation timeout in seconds.

    Returns:
        CompileResult with success status and compiler output.
    """
    cmd = [compiler] + flags + [source_path, "-o", output_path]
    logging.info(f"    Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
        )
        return CompileResult(
            success=(result.returncode == 0),
            returncode=result.returncode,
            stdout=result.stdout or "",
            stderr=result.stderr or "",
        )
    except subprocess.TimeoutExpired:
        return CompileResult(
            success=False,
            returncode=-1,
            stdout="",
            stderr=f"Compilation timed out after {timeout}s",
        )
    except FileNotFoundError:
        return CompileResult(
            success=False,
            returncode=-1,
            stdout="",
            stderr=f"Compiler not found: {compiler}",
        )


def run_binary(binary_path: str, stdin_data: Optional[str] = None,
               timeout: int = 30) -> RunResult:
    """
    Execute a compiled binary with optional stdin data.

    Args:
        binary_path: Path to the compiled binary.
        stdin_data: Optional string to feed to stdin.
        timeout: Execution timeout in seconds.

    Returns:
        RunResult with output, timing, and status information.
    """
    try:
        result = subprocess.run(
            [binary_path],
            input=stdin_data,
            capture_output=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
        )
        return RunResult(
            success=(result.returncode == 0),
            stdout=result.stdout or "",
            stderr=result.stderr or "",
            elapsed=0.0,  # Actual timing comes from the harness stdout
            returncode=result.returncode,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        return RunResult(
            success=False,
            stdout="",
            stderr=f"Execution timed out after {timeout}s",
            elapsed=float(timeout),
            returncode=-1,
            timed_out=True,
        )
    except Exception as e:
        return RunResult(
            success=False,
            stdout="",
            stderr=str(e),
            elapsed=0.0,
            returncode=-1,
            timed_out=False,
        )


def validate_output(actual: str, expected: str,
                    tolerance: float = 1e-6) -> bool:
    """
    Compare actual output against expected output.

    Supports:
        - Exact integer match
        - Floating-point comparison with tolerance

    Args:
        actual: The actual output string (stripped).
        expected: The expected output string (stripped).
        tolerance: Floating-point comparison tolerance.

    Returns:
        True if outputs match within tolerance.
    """
    actual = (actual or "").strip()
    expected = (expected or "").strip()

    if actual == expected:
        return True

    # Try numeric comparison
    try:
        actual_val = float(actual)
        expected_val = float(expected)
        if expected_val == 0.0:
            return abs(actual_val) < tolerance
        return abs(actual_val - expected_val) / max(abs(expected_val), 1e-12) < tolerance
    except ValueError:
        pass

    return False

def compute_metrics(times: List[float]) -> Dict[str, float]:
    """
    Compute summary statistics for a list of execution times.

    Args:
        times: List of execution times in seconds.

    Returns:
        Dict with keys: mean, std_dev, min, max.
    """
    if not times:
        return {"mean": 0.0, "std_dev": 0.0, "min": 0.0, "max": 0.0}

    mean = statistics.mean(times)
    std_dev = statistics.stdev(times) if len(times) > 1 else 0.0
    return {
        "mean": mean,
        "std_dev": std_dev,
        "min": min(times),
        "max": max(times),
    }


def estimate_hardware_utilization(
    problem_name: str, N: int, mean_time: float,
    paradigm: str, hardware_spec: Dict[str, Any]
) -> str:
    """
    Estimate hardware utilization (GFLOPS or GB/s) based on
    the problem's estimated workload.

    For graph problems on an NxN adjacency matrix:
    - edge_count, highest_degree: ~O(N^2) operations (scan full matrix)
    - count_components, largest_component: ~O(N^2) with BFS/DFS
    - shortest_path: ~O(N^2) with BFS

    Args:
        problem_name: Name of the problem (used to estimate FLOPs).
        N: Matrix dimension.
        mean_time: Average execution time in seconds.
        paradigm: "openmp" or "cuda".

    Returns:
        Human-readable string like "1.23 GFLOPS" or "4.56 GB/s".
    """
    if mean_time <= 0:
        return "N/A"

    # Estimate operations based on problem type
    # Simple scan problems: ~N^2 ops; graph traversals: ~N^2 ops
    estimated_ops = N * N

    # Memory traffic: reading an NxN int matrix
    bytes_accessed = N * N * 4  # 4 bytes per int

    gflops = (estimated_ops / mean_time) / 1e9
    gbs = (bytes_accessed / mean_time) / 1e9

    hw = hardware_spec.get("cpu", {}) if paradigm == "openmp" else hardware_spec.get("gpu", {})
    peak = hw.get("peak_gflops_fp64", 0) if paradigm == "openmp" else hw.get("peak_gflops_fp32", 0)
    peak_bw = hw.get("memory_bandwidth_gbs", 0)

    utilization_compute = (gflops / peak) * 100 if peak > 0 else 0
    utilization_memory = (gbs / peak_bw) * 100 if peak_bw > 0 else 0

    return (
        f"{gflops:.3f} GFLOPS ({utilization_compute:.1f}% peak) | "
        f"{gbs:.3f} GB/s ({utilization_memory:.1f}% BW)"
    )


def aggregate_results(results: List[Dict[str, Any]],
                      output_csv: str,
                      append: bool = False) -> None:
    """
    Write benchmark results to a summary CSV file.

    Args:
        results: List of result dicts, one per problem.
        output_csv: Output file path.
    """
    fieldnames = [
        "Problem_Name",
        "Pass@1",
        "Cycles_to_Success",
        "Mean_Time",
        "Std_Dev",
        "Speedup_Ratio",
        "Hardware_Utilization",
        "LLM_Latency",
        "Input_Tokens",
        "Output_Tokens",
        "Status",
    ]

    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)

    mode = "a" if append and os.path.exists(output_csv) else "w"
    write_header = not (append and os.path.exists(output_csv))

    with open(output_csv, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_harness_output(stdout: str) -> Tuple[List[float], str]:
    """
    Parse the standardized output format from generated test harnesses.

    Expected stdout format (one per line):
        TIME:<seconds>
        RESULT:<value>

    Args:
        stdout: Raw stdout from harness execution.

    Returns:
        Tuple of (list of times, result string).
    """
    times = []
    result = ""

    for line in (stdout or "").strip().splitlines():
        line = line.strip()
        if line.startswith("TIME:"):
            try:
                t = float(line.split(":", 1)[1])
                times.append(t)
            except ValueError:
                pass
        elif line.startswith("RESULT:"):
            result = line.split(":", 1)[1].strip()

    return times, result


def clean(directory: str, extensions: Optional[List[str]] = None) -> int:
    """
    Remove compiled binaries, object files, and temporary source files.

    Args:
        directory: Directory to clean.
        extensions: File extensions to remove (default: common build artifacts).

    Returns:
        Number of files removed.
    """
    if extensions is None:
        extensions = [".o", ".obj", ".out", ".exe"]

    removed = 0
    for root, dirs, files in os.walk(directory):
        for fname in files:
            fpath = os.path.join(root, fname)
            _, ext = os.path.splitext(fname)
            # Remove by extension
            if ext in extensions:
                os.remove(fpath)
                removed += 1
            # Remove generated harness source files
            elif fname.startswith("harness_") and ext in (".cpp", ".cu"):
                os.remove(fpath)
                removed += 1
            # Remove binaries (no extension, executable)
            elif fname.startswith("harness_") and ext == "":
                os.remove(fpath)
                removed += 1

    return removed


def build_prompt_from_stub(problem: ProblemInfo) -> str:
    """
    Construct a generation prompt from a ParEval stub for HPCCoder.

    The prompt includes the full docstring and function signature,
    asking the model to complete the function body.

    Args:
        problem: Parsed ProblemInfo from an eval stub.

    Returns:
        Prompt string ready for HPCCoder.generate().
    """
    if problem.paradigm == "openmp":
        return (
            f"Complete the following OpenMP parallel function. "
            f"Return ONLY the complete function implementation including the signature. "
            f"Do not include main() or any test code.\n\n"
            f"/*{problem.docstring}*/\n"
            f"{problem.signature}\n"
        )
    else:
        return (
            f"Complete the following CUDA kernel function. "
            f"Return ONLY the complete kernel implementation including the __global__ signature. "
            f"Do not include main() or any host code.\n\n"
            f"/*{problem.docstring}*/\n"
            f"{problem.signature}\n"
        )


def extract_function_body(generated_code: str, func_name: str) -> str:
    """
    Extract the complete function (signature + body) from generated code.

    Handles cases where the model generates extra includes, main(), etc.
    We want just the target function.

    Args:
        generated_code: Raw code from HPCCoder.
        func_name: The expected function name to extract.

    Returns:
        The extracted function code, or the full generated code as fallback.
    """
    # 1. Try to find the function using a structured regex that looks for 
    # logical boundaries (start of line, semicolon, or brace).
    # This prevents greedy matching from capturing preceding #include or #define.
    
    # Pattern explanation:
    # - (?:^|[\n;}}])\s* : Start of string or after a boundary
    # - ( : Start capture group 1
    # - (?:__global__\s+)? : Optional CUDA kernel marker
    # - (?:[\w:*&]+(?:\s*<[\w\s,:*&]+>)?\s+)? : Optional return type (with template support)
    # - {re.escape(func_name)} : The target function name
    # - \s*\([^)]*\)\s*\{{ : Parameters and opening brace
    pattern = re.compile(
        rf'(?:^|[\n;}}])\s*((?:__global__\s+)?(?:[\w:*&]+(?:\s*<[\w\s,:*&]+>)?\s+)?{re.escape(func_name)}\s*\([^)]*\)\s*\{{)',
        re.MULTILINE
    )
    
    match = pattern.search(generated_code)
    if not match:
        # Fallback to a slightly more lenient pattern if the above fails
        # but still avoid matching across lines if possible
        pattern = re.compile(
            rf'((?:__global__\s+)?(?:[\w:*&]+(?:\s*<[\w\s,:*&]+>)?\s+){re.escape(func_name)}\s*\([^)]*\)\s*\{{)',
            re.DOTALL
        )
        match = pattern.search(generated_code)
        if not match:
            return generated_code

    start = match.start(1) # Use the start of capture group 1
    
    # 2. Find the matching closing brace
    brace_count = 0
    pos = match.end() - 1  # Position of the opening {
    for i in range(pos, len(generated_code)):
        if generated_code[i] == '{':
            brace_count += 1
        elif generated_code[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                final_code = generated_code[start:i + 1]
                # Safety net: Ensure #pragma is on its own line if it isn't already
                final_code = re.sub(r'([^\n])\s*(#pragma\s+omp)', r'\1\n\2', final_code)
                return final_code
    
    final_code = generated_code[start:]
    final_code = re.sub(r'([^\n])\s*(#pragma\s+omp)', r'\1\n\2', final_code)
    return final_code


def parse_matrix_from_string(s: str) -> Tuple[Optional[List[int]], int]:
    """
    Parse a matrix string like '[[0, 1, 0], [1, 0, 1], [0, 1, 0]]'
    into a flat list of integers and the dimension N.
    """
    if not s or not isinstance(s, str):
        return None, 0

    # Extract the part between outer brackets to avoid trailing parameters
    # Matches the first nested list structure found
    match = re.search(r'\[\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)*\]', s)
    if not match:
        return None, 0

    matrix_str = match.group(0)
    # Use json.loads to safely parse the nested list structure
    try:
        nested_list = json.loads(matrix_str)
        if not isinstance(nested_list, list) or not nested_list:
            return None, 0

        N = len(nested_list)
        flat_list = []
        for row in nested_list:
            if not isinstance(row, list) or len(row) != N:
                return None, 0
            flat_list.extend(row)

        return flat_list, N
    except (json.JSONDecodeError, TypeError, ValueError):
        # Fallback to regex if JSON fails (e.g. if single quotes were used or slightly invalid JSON)
        cleaned = re.sub(r'[\[\]\s]', '', matrix_str)
        if not cleaned:
            return None, 0
        try:
            flat_list = [int(x) for x in cleaned.split(',') if x]
            N = int(math.sqrt(len(flat_list)))
            if N * N != len(flat_list):
                return None, 0
            return flat_list, N
        except ValueError:
            return None, 0


def save_generated_kernel(code: str, problem_name: str, directory: str, paradigm: str, attempt: Optional[int] = None):
    """
    Save the generated kernel code to a file for manual analysis.

    Args:
        code: Generated function body.
        problem_name: Name of the problem.
        directory: Target directory.
        paradigm: "openmp" or "cuda".
        attempt: Optional attempt number to include in the filename.
    """
    os.makedirs(directory, exist_ok=True)
    ext = ".cpp" if paradigm == "openmp" else ".cu"
    filename = f"{problem_name}_attempt{attempt}" if attempt is not None else problem_name
    filepath = os.path.join(directory, f"{filename}{ext}")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(code)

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
    logger.info(f"  Prompting model for '{problem.name}' implementation...")

    generated = model.generate(prompt=prompt, context=context)
    # Extract just the target function
    func_code = extract_function_body(generated, problem.func_name)
    logger.debug(f"  Generated code:\n{func_code[:200]}...")
    return func_code


def benchmark_problem(
    problem: ProblemInfo,
    implementation: str,
    work_dir: str,
    logger,
    generate_harness_fn,
    ext: str,
    hardware_spec: Dict[str, Any],
    paradigm: str,
    compiler: str,
    compile_flags: List[str],
    timeout: int,
    matrix_size: int,
    num_iterations: int,
) -> Dict[str, Any]:
    """
    Generic benchmark pipeline for one problem:
    1. compile to check syntax correctness
    2. evaluate on the sample test case for functional correctness
    3. benchmark on the sample case
    """
    result = {
        "Problem_Name": problem.name,
        "Pass@1": 0,
        "Cycles_to_Success": 0,
        "Mean_Time": 0.0,
        "Std_Dev": 0.0,
        "Speedup_Ratio": "N/A",
        "Hardware_Utilization": "N/A",
        "LLM_Latency": 0.0,
        "Input_Tokens": 0,
        "Output_Tokens": 0,
        "Status": "Unknown",
    }

    # Retrieve sample test case
    example_data, example_N = parse_matrix_from_string(problem.example_input)
    if not example_data or not problem.example_output:
        logger.warning(f"  No sample case available for problem '{problem.name}'.")
        result["Status"] = "No Sample Case"
        return result

    # 1. Compile to check syntax correctness (using the sample case harness)
    logger.info(f"  Generating and compiling harness for sample case (N={example_N}) to check syntax...")
    harness_code = generate_harness_fn(
        problem, implementation, N=example_N, num_iterations=num_iterations, matrix_data=example_data
    )
    source_path = os.path.join(work_dir, f"harness_{problem.name}{ext}")
    binary_path = os.path.join(work_dir, f"harness_{problem.name}")

    with open(source_path, "w", encoding="utf-8") as f:
        f.write(harness_code)

    comp = compile_source(source_path, binary_path, compiler, compile_flags, timeout=timeout)
    if not comp.success:
        error_msg = (comp.stderr or "").strip() or (comp.stdout or "").strip()
        logger.error(f"  Compile failed: \n{error_msg}")
        result["Status"] = "Compile Error"
        return result

    logger.info(f"  Compilation successful (syntax check passed).")

    # 2. Evaluate on the sample test case for functional correctness
    logger.info(f"  Running harness to evaluate functional correctness...")
    run = run_binary(binary_path, timeout=timeout)
    if run.timed_out:
        logger.warning(f"  Execution timed out after {timeout}s")
        result["Status"] = "Timeout"
        return result
    if not run.success:
        logger.error(f"  Runtime error (exit code {run.returncode}): {(run.stderr or '')[:500]}")
        result["Status"] = "Runtime Error"
        return result

    # Parse output results and timing
    times, actual_result = parse_harness_output(run.stdout)
    val_passed = validate_output(actual_result, problem.example_output)
    if not val_passed:
        logger.warning(f"  Validation FAILED: got '{actual_result}', expected '{problem.example_output}'")
        result["Status"] = "Validation Error"
        return result

    logger.info("  Validation PASSED.")

    # 3. Lastly benchmark on the sample case (compute performance metrics from the run)
    logger.info(f"  Benchmarking on the sample case: got {len(times)} timing samples")
    result["Status"] = "Success"

    # Compute metrics based on sample case run times
    metrics = compute_metrics(times)
    result["Mean_Time"] = round(metrics["mean"], 9)
    result["Std_Dev"] = round(metrics["std_dev"], 9)
    result["Hardware_Utilization"] = estimate_hardware_utilization(
        problem.name, example_N, metrics["mean"], paradigm=paradigm, hardware_spec=hardware_spec
    )

    return result


def benchmark_with_retries(
    problem: ProblemInfo,
    model,
    work_dir: str,
    logger,
    generate_harness_fn,
    ext: str,
    hardware_spec: Dict[str, Any],
    paradigm: str,
    compiler: str,
    compile_flags: List[str],
    timeout: int,
    matrix_size: int,
    num_iterations: int,
    max_retries: int,
    save_generated_code: bool,
    generated_code_dir: str,
    context: Optional[str] = None,
    impl_code: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the benchmark with self-correction: if the first attempt fails,
    re-prompt the model up to max_retries times.
    """
    # Check if sample case exists first
    example_data, example_N = parse_matrix_from_string(problem.example_input)
    if not example_data or not problem.example_output:
        logger.warning(f"  No sample case available for problem '{problem.name}'. Skipping generation.")
        return {
            "Problem_Name": problem.name,
            "Pass@1": 0,
            "Cycles_to_Success": 0,
            "Mean_Time": 0.0,
            "Std_Dev": 0.0,
            "Speedup_Ratio": "N/A",
            "Hardware_Utilization": "N/A",
            "LLM_Latency": 0.0,
            "Input_Tokens": 0,
            "Output_Tokens": 0,
            "Status": "No Sample Case",
        }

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
                "LLM_Latency": 0.0,
                "Input_Tokens": 0,
                "Output_Tokens": 0,
                "Status": "No Implementation",
            }

        # Save generated kernel for manual analysis (all attempts)
        if save_generated_code:
            save_generated_kernel(
                implementation, problem.name, generated_code_dir, paradigm, attempt=attempt
            )

        # Run benchmark
        result = benchmark_problem(
            problem=problem,
            implementation=implementation,
            work_dir=work_dir,
            logger=logger,
            generate_harness_fn=generate_harness_fn,
            ext=ext,
            hardware_spec=hardware_spec,
            paradigm=paradigm,
            compiler=compiler,
            compile_flags=compile_flags,
            timeout=timeout,
            matrix_size=matrix_size,
            num_iterations=num_iterations,
        )

        # Capture LLM metrics if available
        if hasattr(model, 'last_latency'):
            result["LLM_Latency"] = round(model.last_latency, 4)
        if hasattr(model, 'last_input_tokens'):
            result["Input_Tokens"] = model.last_input_tokens
        if hasattr(model, 'last_output_tokens'):
            result["Output_Tokens"] = model.last_output_tokens

        # Track self-correction metrics
        if result["Status"] == "Success":
            result["Pass@1"] = 1 if attempt == 1 else 0
            result["Cycles_to_Success"] = attempt
            return result

        logger.warning(f"  Attempt {attempt} failed: {result['Status']}")

    # All retries exhausted
    result["Cycles_to_Success"] = max_retries
    return result


def run_generic_suite(
    paradigm: str,
    ext: str,
    generate_harness_fn,
    evals_dir: str,
    model,
    logger,
    hardware_spec: Dict[str, Any],
    retriever=None,
    retrieval_model=None,
    use_rag: bool = True,
    impl_dir: Optional[str] = None,
    output_csv: str = "summary.csv",
    matrix_size: int = 512,
    num_iterations: int = 10,
    timeout_seconds: int = 30,
    max_retries: int = 5,
    compiler: str = "g++",
    compile_flags: Optional[List[str]] = None,
    save_generated_code: bool = True,
    generated_code_dir: str = "impl/evaluation/results/generated",
    filter_problems: Optional[List[str]] = None,
    append_results: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generic suite runner for any paradigm.
    """
    if compile_flags is None:
        compile_flags = []

    # Create working directory for build artifacts
    work_dir = os.path.join("impl", "evaluation", f"_build_{paradigm}")
    os.makedirs(work_dir, exist_ok=True)

    # Discover problems
    logger.info(f"Discovering {paradigm.upper()} problems in {evals_dir}/{paradigm}/...")
    problems = discover_problems(evals_dir, paradigm)
    
    if filter_problems:
        problems = [p for p in problems if p.name in filter_problems]
        logger.info(f"Filtering problems. Remaining: {[p.name for p in problems]}")
    else:
        logger.info(f"Found {len(problems)} problems: {[p.name for p in problems]}")

    if not problems:
        logger.error(f"No {paradigm.upper()} problems found.")
        return []

    # Pre-retrieve all RAG contexts if enabled (VRAM optimization)
    rag_contexts = {}
    if use_rag and retriever:
        logger.info("Pre-retrieving RAG context for all problems...")
        for problem in problems:
            prompt = build_prompt_from_stub(problem)
            processed_prompt = prompt
            if retrieval_model:
                # If retrieval_model is a GenerationModel (like HPCCoder), it will lazy-load
                processed_prompt = retrieval_model.process_query(prompt)
            
            rag_contexts[problem.name] = retriever.retrieve(processed_prompt)
        
        logger.info("All RAG contexts retrieved. Unloading retriever models...")
        # Unload retrieval model if it supports it
        if hasattr(retrieval_model, 'unload'):
            retrieval_model.unload()
        
        # Unload retriever strategy models (e.g. SentenceTransformer)
        if hasattr(retriever, 'strategies'):
            for s in retriever.strategies:
                if hasattr(s, 'unload'):
                    s.unload()
        logger.info("Retriever models offloaded from VRAM.")

    # Load optional pre-written implementations
    impl_cache: Dict[str, str] = {}
    if impl_dir:
        logger.info(f"Loading implementations from {impl_dir}/...")
        for problem in problems:
            impl_path = os.path.join(impl_dir, f"{problem.name}{ext}")
            if os.path.isfile(impl_path):
                with open(impl_path, "r") as f:
                    impl_cache[problem.name] = f.read()
                logger.info(f"  Loaded implementation for '{problem.name}'")

    # Run benchmarks
    results = []
    for problem in problems:
        logger.info(f"\n{'─' * 50}")
        logger.info(f"Problem: {problem.name}")
        logger.info(f"  Function: {problem.func_name}")
        logger.info(f"  Signature: {problem.signature}")
        logger.info(f"{'─' * 50}")

        impl_code = impl_cache.get(problem.name)

        # Use pre-retrieved RAG context if enabled
        context = rag_contexts.get(problem.name) if use_rag else None
        if use_rag:
            logger.info(f"  Using pre-retrieved context (length: {len(context or '')})")

        result = benchmark_with_retries(
            problem=problem,
            model=model,
            work_dir=work_dir,
            logger=logger,
            generate_harness_fn=generate_harness_fn,
            ext=ext,
            hardware_spec=hardware_spec,
            paradigm=paradigm,
            compiler=compiler,
            compile_flags=compile_flags,
            timeout=timeout_seconds,
            matrix_size=matrix_size,
            num_iterations=num_iterations,
            max_retries=max_retries,
            save_generated_code=save_generated_code,
            generated_code_dir=generated_code_dir,
            context=context,
            impl_code=impl_code,
        )
        results.append(result)

        logger.info(
            f"  → {result['Status']} | "
            f"Pass@1={result['Pass@1']} | "
            f"Cycles={result['Cycles_to_Success']} | "
            f"Mean={result['Mean_Time']}s"
        )

    # Aggregate and save results
    logger.info(f"\nWriting results to {output_csv} (append={append_results})...")
    aggregate_results(results, output_csv, append=append_results)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info(f"{paradigm.upper()} SUMMARY")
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

    # Unload generation model at the end of the suite
    if hasattr(model, 'unload'):
        model.unload()

    logger.info(f"{paradigm.upper()} suite done.")
    return results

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
import logging
import subprocess
import statistics
import json
from typing import List, Dict, Any, Optional, Tuple, NamedTuple
from pathlib import Path


# Hardware Constants
HARDWARE_SPEC = {
    "cpu": {
        "name": "AMD Ryzen 7 6800HS",
        "cores": 8,
        "threads": 16,
        "base_clock_ghz": 3.2,
        "boost_clock_ghz": 4.7,
        # FP64 theoretical peak: cores × (FMA ops/cycle) × clock
        # Zen 3+: 2 FMA units × 4 FP64/FMA = 8 FP64 ops/cycle/core
        "peak_gflops_fp64": 8 * 8 * 4.7,   # ~300 GFLOPS
        "peak_gflops_fp32": 8 * 16 * 4.7,  # ~601 GFLOPS
        "memory_bandwidth_gbs": 51.2,       # DDR5-6400 dual channel
    },
    "gpu": {
        "name": "AMD Radeon 680M (iGPU)",
        "compute_units": 12,
        "peak_gflops_fp32": 3379,   # ~3.4 TFLOPS
        "peak_gflops_fp64": 211,    # ~0.2 TFLOPS (1/16 rate)
        "memory_bandwidth_gbs": 51.2,  # Shared system memory
    },
}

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

    Args:
        name: Logger name (typically the benchmark script name).
        log_file: Optional path to a log file.
        level: Logging level (default INFO).

    Returns:
        Configured logging.Logger instance.
    """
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
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a")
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
    with open(filepath, "r") as f:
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
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CompileResult(
            success=(result.returncode == 0),
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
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
            text=True,
            timeout=timeout,
        )
        return RunResult(
            success=(result.returncode == 0),
            stdout=result.stdout,
            stderr=result.stderr,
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
    actual = actual.strip()
    expected = expected.strip()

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
    paradigm: str = "openmp"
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

    hw = HARDWARE_SPEC["cpu"] if paradigm == "openmp" else HARDWARE_SPEC["gpu"]
    peak = hw["peak_gflops_fp64"] if paradigm == "openmp" else hw["peak_gflops_fp32"]
    peak_bw = hw["memory_bandwidth_gbs"]

    utilization_compute = (gflops / peak) * 100 if peak > 0 else 0
    utilization_memory = (gbs / peak_bw) * 100 if peak_bw > 0 else 0

    return (
        f"{gflops:.3f} GFLOPS ({utilization_compute:.1f}% peak) | "
        f"{gbs:.3f} GB/s ({utilization_memory:.1f}% BW)"
    )


def aggregate_results(results: List[Dict[str, Any]],
                      output_csv: str) -> None:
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
        "Status",
    ]

    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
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

    for line in stdout.strip().splitlines():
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
    # Try to find the function by name and extract its full body with brace matching
    # Look for the function signature
    pattern = re.compile(
        rf'((?:__global__\s+)?(?:int|void|double|float|size_t)\s+{re.escape(func_name)}\s*\([^)]*\)\s*\{{)',
        re.DOTALL
    )
    match = pattern.search(generated_code)

    if not match:
        # Fallback: return everything (strip includes/main if present)
        return generated_code

    start = match.start()
    # Now find the matching closing brace
    brace_count = 0
    pos = match.end() - 1  # Position of the opening {
    for i in range(pos, len(generated_code)):
        if generated_code[i] == '{':
            brace_count += 1
        elif generated_code[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                return generated_code[start:i + 1]
    return generated_code[start:]


def parse_matrix_from_string(s: str) -> Tuple[Optional[List[int]], int]:
    """
    Parse a matrix string like '[[0, 1, 0], [1, 0, 1], [0, 1, 0]]'
    into a flat list of integers and the dimension N.
    """
    if not s:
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
    with open(filepath, "w") as f:
        f.write(code)

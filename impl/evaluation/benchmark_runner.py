"""
benchmark_runner.py — Orchestrator for HPC benchmark suites.

Loads benchmark.config.yaml, initializes the model/retriever,
and delegates to the OpenMP and CUDA benchmark modules.
"""

import os
import sys
import yaml
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

from impl.evaluation.utils import setup_logger

@dataclass
class SuiteConfig:
    """Per-suite (openmp / cuda) configuration."""
    compiler: str
    compile_flags: List[str]
    impl_dir: Optional[str]
    output_csv: str
    log_file: str


@dataclass
class BenchmarkConfig:
    """Parsed benchmark.config.yaml."""
    suite: str                          # "openmp", "cuda", or "all"
    evals_dir: str
    matrix_size: int
    num_iterations: int
    timeout_seconds: int
    max_retries: int
    run_name: str
    model_name: str
    skip_model: bool
    save_generated_code: bool
    generated_code_dir: str
    hardware: Dict[str, Any]
    openmp: SuiteConfig
    cuda: SuiteConfig


def _substitute_variables(data: Any, variables: Dict[str, str]) -> Any:
    """Recursively substitute $variable in string values."""
    if isinstance(data, str):
        for k, v in variables.items():
            data = data.replace(f"${k}", str(v))
        return data
    elif isinstance(data, dict):
        return {k: _substitute_variables(v, variables) for k, v in data.items()}
    elif isinstance(data, list):
        return [_substitute_variables(v, variables) for v in data]
    else:
        return data


def load_config(config_path: str) -> BenchmarkConfig:
    """
    Load and validate benchmark.config.yaml.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed BenchmarkConfig.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If required keys are missing or invalid.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config format in {config_path}")

    # Handle variable substitution (primarily for $name)
    run_name = raw.get("name", "base")
    variables = {"name": run_name}
    raw = _substitute_variables(raw, variables)

    # Validate suite selection
    suite = raw.get("suite", "all").lower()
    if suite not in ("openmp", "cuda", "all"):
        raise ValueError(
            f"Invalid suite '{suite}'. Must be 'openmp', 'cuda', or 'all'."
        )

    # Parse model settings
    model_cfg = raw.get("model", {})

    # Parse per-suite settings
    omp_raw = raw.get("openmp", {})
    cuda_raw = raw.get("cuda", {})

    omp_config = SuiteConfig(
        compiler=omp_raw.get("compiler", "g++"),
        compile_flags=omp_raw.get("compile_flags", ["-fopenmp", "-O3", "-std=c++17"]),
        impl_dir=omp_raw.get("impl_dir"),
        output_csv=omp_raw.get("output_csv", "impl/evaluation/summary_report_omp.csv"),
        log_file=omp_raw.get("log_file", "impl/evaluation/benchmark_omp.log"),
    )

    cuda_config = SuiteConfig(
        compiler=cuda_raw.get("compiler", "nvcc"),
        compile_flags=cuda_raw.get("compile_flags", ["-O3", "-std=c++17"]),
        impl_dir=cuda_raw.get("impl_dir"),
        output_csv=cuda_raw.get("output_csv", "impl/evaluation/summary_report_cuda.csv"),
        log_file=cuda_raw.get("log_file", "impl/evaluation/benchmark_cuda.log"),
    )

    return BenchmarkConfig(
        suite=suite,
        evals_dir=raw.get("evals_dir", "data/evals"),
        matrix_size=raw.get("matrix_size", 512),
        num_iterations=raw.get("num_iterations", 10),
        timeout_seconds=raw.get("timeout_seconds", 30),
        max_retries=raw.get("max_retries", 5),
        run_name=run_name,
        model_name=model_cfg.get("name", "hpc-coder"),
        skip_model=model_cfg.get("skip_model", False),
        save_generated_code=raw.get("save_generated_code", True),
        generated_code_dir=raw.get("generated_code_dir", "impl/evaluation/results/generated"),
        hardware=raw.get("hardware", {}),
        openmp=omp_config,
        cuda=cuda_config,
    )


class BenchmarkRunner:
    """
    Orchestrates benchmark suite execution.

    Reads config, delegates to benchmark_omp.run_suite() and/or
    benchmark_cuda.run_suite(), and aggregates results.
    """

    def __init__(self, config_path: str = "benchmark.config.yaml"):
        self.config = load_config(config_path)
        self.logger = setup_logger(
            "benchmark_runner",
            log_file="impl/evaluation/results/benchmark_runner.log",
        )

    def run_all(
        self,
        model,
        retriever=None,
        retrieval_model=None,
        use_rag: bool = True,
        filter_problems: Optional[List[str]] = None,
        append_results: bool = False,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run the selected benchmark suite(s).

        Args:
            model: HPCCoder model instance (or None if skip_model).
            retriever: Optional retriever for RAG context.
            retrieval_model: Optional retrieval model for query processing.
            use_rag: Whether to use RAG context.

        Returns:
            Dict mapping suite name to list of result dicts.
            e.g. {"openmp": [...], "cuda": [...]}
        """
        cfg = self.config
        results: Dict[str, List[Dict[str, Any]]] = {}

        self.logger.info("=" * 60)
        self.logger.info("HPC Benchmark Runner")
        self.logger.info(f"  Suite:          {cfg.suite}")
        self.logger.info(f"  Evals dir:      {cfg.evals_dir}")
        self.logger.info(f"  Matrix size:    {cfg.matrix_size}")
        self.logger.info(f"  Iterations:     {cfg.num_iterations}")
        self.logger.info(f"  Timeout:        {cfg.timeout_seconds}s")
        self.logger.info(f"  Max retries:    {cfg.max_retries}")
        self.logger.info(f"  RAG enabled:    {use_rag}")
        self.logger.info(f"  Save kernels:   {cfg.save_generated_code}")
        self.logger.info("=" * 60)

        # Run OpenMP suite
        if cfg.suite in ("openmp", "all"):
            self.logger.info("\n>>> Starting OpenMP suite...")
            omp_logger = setup_logger("benchmark_omp", cfg.openmp.log_file)
            try:
                from impl.evaluation.benchmark_omp import run_suite as run_omp
                omp_results = run_omp(
                    evals_dir=cfg.evals_dir,
                    model=model,
                    logger=omp_logger,
                    retriever=retriever,
                    retrieval_model=retrieval_model,
                    use_rag=use_rag,
                    impl_dir=cfg.openmp.impl_dir,
                    output_csv=cfg.openmp.output_csv,
                    matrix_size=cfg.matrix_size,
                    num_iterations=cfg.num_iterations,
                    timeout_seconds=cfg.timeout_seconds,
                    max_retries=cfg.max_retries,
                    compiler=cfg.openmp.compiler,
                    compile_flags=cfg.openmp.compile_flags,
                    save_generated_code=cfg.save_generated_code,
                    generated_code_dir=cfg.generated_code_dir,
                    hardware_spec=cfg.hardware,
                    filter_problems=filter_problems,
                    append_results=append_results,
                )
                results["openmp"] = omp_results
            except Exception as e:
                self.logger.error(f"OpenMP suite failed: {e}", exc_info=True)
                results["openmp"] = []

        # Run CUDA suite
        if cfg.suite in ("cuda", "all"):
            self.logger.info("\n>>> Starting CUDA suite...")
            cuda_logger = setup_logger("benchmark_cuda", cfg.cuda.log_file)
            try:
                from impl.evaluation.benchmark_cuda import run_suite as run_cuda
                cuda_results = run_cuda(
                    evals_dir=cfg.evals_dir,
                    model=model,
                    logger=cuda_logger,
                    retriever=retriever,
                    retrieval_model=retrieval_model,
                    use_rag=use_rag,
                    impl_dir=cfg.cuda.impl_dir,
                    output_csv=cfg.cuda.output_csv,
                    matrix_size=cfg.matrix_size,
                    num_iterations=cfg.num_iterations,
                    timeout_seconds=cfg.timeout_seconds,
                    max_retries=cfg.max_retries,
                    compiler=cfg.cuda.compiler,
                    compile_flags=cfg.cuda.compile_flags,
                    save_generated_code=cfg.save_generated_code,
                    generated_code_dir=cfg.generated_code_dir,
                    hardware_spec=cfg.hardware,
                    filter_problems=filter_problems,
                    append_results=append_results,
                )
                results["cuda"] = cuda_results
            except Exception as e:
                self.logger.error(f"CUDA suite failed: {e}", exc_info=True)
                results["cuda"] = []

        # Print combined summary
        self._print_summary(results)
        return results

    def _print_summary(self, results: Dict[str, List[Dict[str, Any]]]) -> None:
        """Print a combined summary across all suites."""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("COMBINED BENCHMARK SUMMARY")
        self.logger.info("=" * 60)

        total = 0
        total_success = 0
        total_pass1 = 0

        for suite_name, suite_results in results.items():
            n = len(suite_results)
            s = sum(1 for r in suite_results if r.get("Status") == "Success")
            p = sum(1 for r in suite_results if r.get("Pass@1") == 1)
            total += n
            total_success += s
            total_pass1 += p
            self.logger.info(
                f"  [{suite_name.upper()}] "
                f"{s}/{n} succeeded, "
                f"Pass@1: {p}/{n}"
            )

        self.logger.info(f"  ────────────────────────────")
        self.logger.info(
            f"  [TOTAL]  "
            f"{total_success}/{total} succeeded, "
            f"Pass@1: {total_pass1}/{total}"
        )
        self.logger.info("=" * 60)

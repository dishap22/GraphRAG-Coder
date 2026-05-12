import argparse
import sys
import json

from dotenv import load_dotenv
from core.pipeline import Pipeline
from impl.models.hpc_coder import HPCCoder
from impl.retrieval.neo4j_retriever import Neo4jRetriever


# Load environment variables at startup
load_dotenv()

def get_model(model_name: str):
    """
    Helper to instantiate the appropriate generation model.
    """
    if model_name.lower() == "hpc-coder":
        return HPCCoder()
    else:
        raise ValueError(f"Unknown model: {model_name}")

def run_interactive(prompt: str, model_name: str = "hpc-coder"):
    """
    Run pipeline in interactive mode.
    """
    print("--- GraphRAG-Coder Interactive Mode ---")
    # Initialize components
    model = get_model(model_name)
    retriever = Neo4jRetriever()

    # Create pipeline
    pipeline = Pipeline(model=model, retriever=retriever)

    # Retrieval
    print("Retrieving context from Knowledge Graph...")
    context = retriever.retrieve(prompt)
    print("\n--- Retrieved Context ---")
    print(context)
    print("--------------------------")

    # Generation
    print("Generating code...")
    code = model.generate(prompt=prompt, context=context)

    print("\n--- Generated Code ---")
    print(code)
    print("----------------------")


def run_eval(config_path: str = "benchmark.config.yaml",
             use_rag: bool = True, model_name: str = "hpc-coder"):
    """
    Run pipeline in evaluation mode.

    Loads the benchmark config, initializes the model and (optionally)
    the RAG retriever, then runs the selected benchmark suite(s).
    """
    from impl.evaluation.benchmark_runner import BenchmarkRunner, load_config

    # Load config to check if model should be skipped
    config = load_config(config_path)

    # Resolve model name from config if not overridden
    effective_model = model_name or config.model_name

    print("--- GraphRAG-Coder Evaluation Mode ---")
    print(f"  Config:    {config_path}")
    print(f"  Suite:     {config.suite}")
    print(f"  RAG:       {'enabled' if use_rag else 'disabled'}")
    print(f"  Model:     {effective_model}")

    # Initialize model
    model = None
    if not config.skip_model:
        print(f"Loading model '{effective_model}'...")
        model = get_model(effective_model)
    else:
        print("Model loading skipped (skip_model: true in config).")

    # Initialize retriever (only if RAG is enabled)
    retriever = None
    if use_rag:
        print("Initializing Knowledge Graph retriever...")
        retriever = Neo4jRetriever()

    # Create pipeline and run eval
    pipeline = Pipeline(model=model, retriever=retriever)
    results = pipeline.run_eval(config_path=config_path, use_rag=use_rag)

    # Print final summary to stdout
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    for suite_name, suite_results in results.items():
        n = len(suite_results)
        s = sum(1 for r in suite_results if r.get("Status") == "Success")
        p = sum(1 for r in suite_results if r.get("Pass@1") == 1)
        print(f"  [{suite_name.upper()}] {s}/{n} succeeded, Pass@1: {p}/{n}")
    print("=" * 60)

    return results


def run_retrieve(prompt: str):
    """
    Run retrieval only to test Knowledge Graph connectivity and results.
    """
    print(f"--- GraphRAG-Coder Retrieval Test ---")
    print(f"Prompt: {prompt}")
    retriever = Neo4jRetriever()
    context = retriever.retrieve(prompt)
    print("\n--- Retrieved Context ---")
    print(context)
    print("--------------------------")


def main():
    parser = argparse.ArgumentParser(description="GraphRAG-Coder: Evaluate SLMs for Parallel Graph Algorithms")
    subparsers = parser.add_subparsers(dest="mode", help="Running mode")

    # Interactive mode parser
    int_parser = subparsers.add_parser("interactive", help="Run in interactive mode")
    int_parser.add_argument("--prompt", type=str, required=True, help="Prompt to generate code for")
    int_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use (e.g., hpc-coder)")

    # Evaluation mode parser
    eval_parser = subparsers.add_parser("eval", help="Run automated benchmarks with RAG")
    eval_parser.add_argument("--config", type=str, default="benchmark.config.yaml",
                             help="Path to benchmark config YAML")
    eval_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use")

    # Baseline evaluation mode parser
    baseline_parser = subparsers.add_parser("eval-baseline", help="Run automated benchmarks without RAG")
    baseline_parser.add_argument("--config", type=str, default="benchmark.config.yaml",
                                 help="Path to benchmark config YAML")
    baseline_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use")

    # Retrieval test mode parser
    retrieve_parser = subparsers.add_parser("retrieve", help="Test KG retrieval for a prompt")
    retrieve_parser.add_argument("--prompt", type=str, required=True, help="Prompt to search for")

    args = parser.parse_args()

    if args.mode == "interactive":
        run_interactive(args.prompt, model_name=args.model)
    elif args.mode == "eval":
        run_eval(config_path=args.config, use_rag=True, model_name=args.model)
    elif args.mode == "eval-baseline":
        run_eval(config_path=args.config, use_rag=False, model_name=args.model)
    elif args.mode == "retrieve":
        run_retrieve(args.prompt)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()

import argparse
import sys
import json
from typing import Optional, List

from dotenv import load_dotenv
from core.pipeline import Pipeline
from impl.models.hpc_coder import HPCCoder
from impl.retrieval.neo4j_retriever import Neo4jRetriever
from impl.retrieval.strategies.cypher_strategy import CypherRetrievalStrategy
from impl.retrieval.strategies.hybrid_strategy import HybridRetrievalStrategy
from impl.retrieval.strategies.vector_strategy import VectorRetrievalStrategy
from impl.retrieval.pruners.flow_based_pruner import FlowBasedPruner
from impl.retrieval.rerankers.reliability_reranker import ReliabilityReranker
from impl.models.gemini_model import GeminiModel



# Load environment variables at startup
load_dotenv()

def get_model(model_name: str):
    """
    Helper to instantiate the appropriate generation model.
    """
    if model_name.lower() == "hpc-coder":
        return HPCCoder()
    elif "gemini" in model_name.lower():
        api_model_name = "gemini-3-flash-preview"
        return GeminiModel(model_name=api_model_name)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def get_retriever(run_name: str):
    """
    Factory to instantiate Neo4jRetriever with the correct components based on run_name.
    """
    if run_name == "base":
        return None

    strategies = None
    pruners = None
    reranker = None

    if run_name == "cypher":
        strategies = [CypherRetrievalStrategy()]
    elif run_name == "hybrid":
        # Default is hybrid anyway, but we can be explicit
        strategies = [HybridRetrievalStrategy(VectorRetrievalStrategy(), CypherRetrievalStrategy())]
    elif run_name == "pruning":
        strategies = [HybridRetrievalStrategy(VectorRetrievalStrategy(), CypherRetrievalStrategy())]
        pruners = [FlowBasedPruner()]
    elif run_name == "rerank":
        strategies = [HybridRetrievalStrategy(VectorRetrievalStrategy(), CypherRetrievalStrategy())]
        reranker = ReliabilityReranker()
        pruners = []  # Disable pruners for rerank mode
    elif run_name == "all":
        strategies = [HybridRetrievalStrategy(VectorRetrievalStrategy(), CypherRetrievalStrategy())]
        pruners = [FlowBasedPruner()]
        reranker = ReliabilityReranker()

    return Neo4jRetriever(strategies=strategies, pruners=pruners, reranker=reranker)

def run_interactive(prompt: str, model_name: str = "hpc-coder"):
    """
    Run pipeline in interactive mode.
    """
    print("--- GraphRAG-Coder Interactive Mode ---")
    # Initialize components
    model = get_model(model_name)
    retriever = get_retriever("hybrid") # Default to hybrid for interactive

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
             use_rag: bool = True, model_name: str = "hpc-coder",
             filter_problems: Optional[List[str]] = None,
             append_results: bool = False):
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

    # Determine effective RAG status
    effective_use_rag = use_rag and config.run_name != "base"

    print("--- GraphRAG-Coder Evaluation Mode ---")
    print(f"  Config:    {config_path}")
    print(f"  Suite:     {config.suite}")
    print(f"  Name:      {config.run_name}")
    print(f"  RAG:       {'enabled' if effective_use_rag else 'disabled'}")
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
    if effective_use_rag:
        print(f"Initializing Knowledge Graph retriever for strategy: {config.run_name}...")
        retriever = get_retriever(config.run_name)

    # Create pipeline and run eval
    pipeline = Pipeline(model=model, retriever=retriever)
    results = pipeline.run_eval(
        config_path=config_path, 
        use_rag=effective_use_rag,
        filter_problems=filter_problems,
        append_results=append_results
    )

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
    retriever = get_retriever("hybrid")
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
    eval_parser.add_argument("--filter", type=str, nargs="+", help="Only run specific problems")
    eval_parser.add_argument("--append", action="store_true", help="Append results to existing CSV")

    # Baseline evaluation mode parser
    baseline_parser = subparsers.add_parser("eval-baseline", help="Run automated benchmarks without RAG")
    baseline_parser.add_argument("--config", type=str, default="benchmark.config.yaml",
                                 help="Path to benchmark config YAML")
    baseline_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use")
    baseline_parser.add_argument("--filter", type=str, nargs="+", help="Only run specific problems")
    baseline_parser.add_argument("--append", action="store_true", help="Append results to existing CSV")

    # Retrieval test mode parser
    retrieve_parser = subparsers.add_parser("retrieve", help="Test KG retrieval for a prompt")
    retrieve_parser.add_argument("--prompt", type=str, required=True, help="Prompt to search for")

    args = parser.parse_args()

    if args.mode == "interactive":
        run_interactive(args.prompt, model_name=args.model)
    elif args.mode == "eval":
        run_eval(config_path=args.config, use_rag=True, model_name=args.model,
                 filter_problems=args.filter, append_results=args.append)
    elif args.mode == "eval-baseline":
        run_eval(config_path=args.config, use_rag=False, model_name=args.model,
                 filter_problems=args.filter, append_results=args.append)
    elif args.mode == "retrieve":
        run_retrieve(args.prompt)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()

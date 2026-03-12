import argparse
import sys
import json

from core.pipeline import Pipeline
from impl.models.local_slm import LocalSLM
from impl.retrievers.neo4j_retriever import Neo4jRetriever
from impl.benchmarks.pareval import ParEvalAdapter
from impl.testers.openmp_tester import OpenMPTester

def run_interactive(prompt: str):
    """
    Run pipeline in interactive mode.
    """
    print("--- GraphRAG-Coder Interactive Mode ---")
    # Initialize components
    model = LocalSLM()
    retriever = Neo4jRetriever()

    # Create pipeline
    pipeline = Pipeline(model=model, retriever=retriever)

    # Execute
    code = pipeline.run_interactive(prompt)

    print("\n--- Generated Code ---")
    print(code)
    print("----------------------")


def run_eval(use_rag: bool = True):
    """
    Run pipeline in evaluation mode.
    """
    mode_name = "Evaluation (RAG)" if use_rag else "Evaluation (Baseline)"
    print(f"--- GraphRAG-Coder {mode_name} Mode ---")
    # Initialize components
    model = LocalSLM()
    retriever = Neo4jRetriever()
    tester = OpenMPTester()
    benchmark = ParEvalAdapter()

    # Create pipeline
    pipeline = Pipeline(model=model, retriever=retriever, tester=tester)

    # Execute
    results = pipeline.run_eval(benchmark, use_rag=use_rag)

    print("\n--- Evaluation Results ---")
    print(json.dumps(results, indent=2))
    print("--------------------------")


def main():
    parser = argparse.ArgumentParser(description="GraphRAG-Coder: Evaluate SLMs for Parallel Graph Algorithms")
    subparsers = parser.add_subparsers(dest="mode", help="Running mode")

    # Interactive mode parser
    int_parser = subparsers.add_parser("interactive", help="Run in interactive mode")
    int_parser.add_argument("--prompt", type=str, required=True, help="Prompt to generate code for")

    # Evaluation mode parser
    eval_parser = subparsers.add_parser("eval", help="Run automated benchmarks with RAG")
    eval_parser.add_argument("--benchmark", type=str, default="pareval", help="Which benchmark to use")

    # Baseline evaluation mode parser
    baseline_parser = subparsers.add_parser("eval-baseline", help="Run automated benchmarks without RAG")
    baseline_parser.add_argument("--benchmark", type=str, default="pareval", help="Which benchmark to use")

    args = parser.parse_args()

    if args.mode == "interactive":
        run_interactive(args.prompt)
    elif args.mode == "eval":
        run_eval(use_rag=True)
    elif args.mode == "eval-baseline":
        run_eval(use_rag=False)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()

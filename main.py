import argparse
import sys
import json

from dotenv import load_dotenv
from core.pipeline import Pipeline
from impl.models.hpc_coder import HPCCoder
from impl.retrievers.neo4j_retriever import Neo4jRetriever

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


def run_eval(use_rag: bool = True, model_name: str = "hpc-coder"):
    """
    Run pipeline in evaluation mode.
    """
    pass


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
    eval_parser.add_argument("--benchmark", type=str, default="pareval", help="Which benchmark to use")
    eval_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use")

    # Baseline evaluation mode parser
    baseline_parser = subparsers.add_parser("eval-baseline", help="Run automated benchmarks without RAG")
    baseline_parser.add_argument("--benchmark", type=str, default="pareval", help="Which benchmark to use")
    baseline_parser.add_argument("--model", type=str, default="hpc-coder", help="Model type to use")

    # Retrieval test mode parser
    retrieve_parser = subparsers.add_parser("retrieve", help="Test KG retrieval for a prompt")
    retrieve_parser.add_argument("--prompt", type=str, required=True, help="Prompt to search for")

    args = parser.parse_args()

    if args.mode == "interactive":
        run_interactive(args.prompt, model_name=args.model)
    elif args.mode == "eval":
        run_eval(use_rag=True, model_name=args.model)
    elif args.mode == "eval-baseline":
        run_eval(use_rag=False, model_name=args.model)
    elif args.mode == "retrieve":
        run_retrieve(args.prompt)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()

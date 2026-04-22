import argparse
import sys
import json

from dotenv import load_dotenv
from core.pipeline import Pipeline
from impl.models.hpc_coder import HPCCoder
from impl.retrievers.neo4j_retriever import Neo4jRetriever
from impl.benchmarks.adapters.pareval import ParEvalAdapter
from impl.testers.openmp_tester import OpenMPTester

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
    tester = OpenMPTester(compiler="g++")

    # Create pipeline
    pipeline = Pipeline(model=model, retriever=retriever, tester=tester)

    max_attempts = 5
    current_prompt = prompt
    for attempt in range(max_attempts):
        print(f"\n--- Attempt {attempt + 1}/{max_attempts} ---")
        
        # We manually call retrieve here to show the user what was found
        print("Retrieving context from Knowledge Graph...")
        context = retriever.retrieve(current_prompt)
        print("\n--- Retrieved Context ---")
        print(context)
        print("--------------------------")

        # Execute
        print("Generating code...")
        code = model.generate(prompt=current_prompt, context=context)

        print("\n--- Generated Code ---")
        print(code)
        print("----------------------")
        
        print("\n--- Testing Generated Code ---")
        test_result = tester.test(current_prompt, code, problem_id="interactive")
        print(json.dumps(test_result, indent=2))
        print("------------------------------")
        
        if not test_result.get("compilation_error", True):
            print("\nCompilation successful.")
            
            # Calculate GigaFLOPS
            exec_time = test_result.get("execution_time", 0.0)
            if exec_time > 0:
                print(f"Execution time: {exec_time:.6f} seconds")
                try:
                    ops_input = input("Enter the estimated number of floating-point operations (or press Enter to skip): ")
                    if ops_input.strip():
                        ops = float(ops_input)
                        gflops = ops / (exec_time * 1e9)
                        print(f"Estimated Performance: {gflops:.6f} GigaFLOPS")
                except ValueError:
                    print("Invalid input for operations. Skipping GigaFLOPS calculation.")
            else:
                print("Execution time was zero or unavailable. Skipping GigaFLOPS calculation.")
            break
        else:
            print("\nCompilation failed. Adjusting prompt and retrying...")
            error_msg = test_result.get("error", "Unknown compilation error, possibly incomplete code.")
            current_prompt = prompt + f"\n\nPrevious attempt failed to compile. The compiler output was:\n{error_msg}\n\nPlease fix the compilation errors. Ensure the code is a complete, compilable C++ program with all required headers."


def run_eval(use_rag: bool = True, model_name: str = "hpc-coder"):
    """
    Run pipeline in evaluation mode.
    """
    mode_name = "Evaluation (RAG)" if use_rag else "Evaluation (Baseline)"
    print(f"--- GraphRAG-Coder {mode_name} Mode ---")
    # Initialize components
    model = get_model(model_name)
    if  use_rag:
        retriever = Neo4jRetriever()
    else:
        retriever = None
    tester = OpenMPTester()
    benchmark = ParEvalAdapter()

    # Create pipeline
    pipeline = Pipeline(model=model, retriever=retriever, tester=tester)

    # Execute
    results = pipeline.run_eval(benchmark, use_rag=use_rag)

    print("\n--- Evaluation Results ---")
    print(json.dumps(results, indent=2))
    print("--------------------------")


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

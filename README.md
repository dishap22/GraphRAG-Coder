# GraphRAG-Coder

Evaluate Small Language Models (SLMs) for Parallel Graph Algorithms.

## Setup Instructions

### 1. Install `uv`
This project uses `uv` for fast dependency management.

Download and install `uv` following the instructions on the [official uv GitHub repository](https://github.com/astral-sh/uv):

```bash
# On macOS and Linux.
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Set up the Environment
Once `uv` is installed, install the project dependencies. From the project root, run:

```bash
uv sync
```
*Note: This will install packages (including PyTorch) into the `.venv` directory based on the `uv.lock` file.*

### 3. Download the ParEval Dataset
To run the benchmarks, you need to clone the ParEval repository into the `data/` directory:

```bash
mkdir -p data
cd data
git clone https://github.com/parallelcodefoundry/ParEval.git
cd ..
```
*Note: The system looks for the graph algorithm dataset specifically at `data/ParEval/prompts/raw/graph`.*

## Usage

You can run GraphRAG-Coder in different modes using the `main.py` entry point. Ensure you run scripts via `uv run` if you haven't activated the virtual environment directly:

### Interactive Mode
Generate OpenMP code for a specific prompt:
```bash
uv run python main.py interactive --prompt "Write an OpenMP parallel version of Breadth-First Search"
```

### Evaluation Mode (with RAG)
Run the automated ParEval benchmarks using the Neo4j Knowledge Graph for context:
```bash
uv run python main.py eval --benchmark pareval --model hpc-coder
```

### Evaluation Mode (Baseline)
Run the automated benchmarks without RAG (baseline generation):
```bash
uv run python main.py eval-baseline --benchmark pareval --model hpc-coder
```

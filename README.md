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

### 3. `.env` setup:

Create a `.env` file in the root directory with the following format:

```
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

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
uv run python main.py eval --config benchmark.config.yaml
```

### Evaluation Mode (Baseline)
Run the automated benchmarks without RAG (baseline generation):
```bash
uv run python main.py eval-baseline --config benchmark.config.yaml
```

### Retrieve Mode

Retrieves context for the prompt to demonstrate retrieval. Does not generate code.


## Building the Knowledge Graph

The graph's schema is provided in `data/knowledge_graph/schema.md`. Please follow the merge guidelines detailed there when adding new nodes or relationships to ensure operations are idempotent and to avoid data redundancies.

### Some Useful Queries

1. To view the entire graph:
```cypher
MATCH (n)-[r]->(m)
RETURN n,r,m;
```

2. To export the graph to `.cypher`:

NOTE: This requires the APOC plugin to be added to the database instance in Neo4j.

```cypher
CALL apoc.export.cypher.all("graph.cypher", {
  useOptimizations: {type: "UNWIND_BATCH", unwindBatchSize: 1000},
  format: "plain"
});
```

Note: This requires the following steps:
- Stop the database instance
- Open the database folder
- Inside the `conf` directory, create or modify `apoc.conf` to include `apoc.export.file.enabled=true`
- Restart the database instance
- After running the command, the exported `graph.cypher` can be found in the `import` folder in the database folder

3. To show the graph's schema:

```cypher
CALL db.schema.visualization();
```

4. To show properties for every node type:

```cypher
CALL db.schema.nodeTypeProperties();
```

5. To show properties for every relationship type:

```cypher
CALL db.schema.relTypeProperties();
```

## Compiling the Report

First install the typst compiler by following the instructions at https://typst.app/open-source/

```bash
cd report
typst compile main.typ
```
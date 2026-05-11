# [OUTDATED - Need to Update] Knowledge Graph Schema

This document defines the structure and property requirements for the parallel graph knowledge graph.

## Node Types and Properties

| Node Label | Property | Type | Mandatory |
| :--- | :--- | :--- | :--- |
| `Framework` | `name` | STRING | Yes |
| | `language` | STRING | Yes |
| | `repository_url` | STRING | Yes |
| | `paper_reference` | STRING | Yes |
| `DataStructure` | `directed` | BOOLEAN | Yes |
| | `memory_layout` | STRING | Yes |
| | `representation_type` | STRING | Yes |
| | `format` | STRING | Yes |
| | `weighted` | BOOLEAN | Yes |
| `Abstraction` | `name` | STRING | Yes |
| | `callback_signature` | STRING | Yes |
| | `description` | STRING | Yes |
| | `parameters` | STRING | Yes |
| `Algorithm` | `name` | STRING | Yes |
| | `description` | STRING | Yes |
| | `complexity` | STRING | Yes |
| | `category` | STRING | Yes |
| `AlgorithmVariant` | `applicability_conditions` | STRING | Yes |
| | `variant_name` | STRING | Yes |
| | `key_idea` | STRING | Yes |
| `AlgorithmFunction` | `side_effects` | STRING | Yes |
| | `signature` | STRING | Yes |
| | `purpose` | STRING | Yes |
| `Optimization` | `description` | STRING | Yes |
| | `trigger_condition` | STRING | Yes |
| | `overhead` | STRING | Yes |
| | `benefit` | STRING | Yes |
| `Dataset` | `directed` | BOOLEAN | Yes |
| | `nodes` | INTEGER | Yes |
| | `source` | STRING | Yes |
| | `edges` | INTEGER | Yes |
| | `graph_type` | STRING | Yes |
| `Hardware` | `compiler` | STRING | Yes |
| | `cores` | INTEGER | Yes |
| | `memory` | STRING | Yes |
| | `cpu_gpu` | STRING | Yes |
| | `architecture` | STRING | Yes |
| `Experiment` | `thread_count` | INTEGER | Yes |
| | `compiler_flags` | STRING | Yes |
| `Implementation` | `language` | STRING | Yes |
| | `repository` | STRING | Yes |
| | `function_name` | STRING | Yes |
| | `file_path` | STRING | Yes |
| `Paper` | `year` | INTEGER | Yes |
| | `contribution_summary` | STRING | Yes |
| | `title` | STRING | Yes |
| | `authors` | LIST<STRING> | Yes |
| | `doi` | STRING | Yes |

---

## Relationships

| Relationship Type | Description |
| :--- | :--- |
| `IMPLEMENTS` | Framework or Implementation implements an Algorithm. |
| `USES` | Framework or Algorithm uses an Abstraction/DataStructure. |
| `HAS_VARIANT` | Algorithm has a specific Variant. |
| `DEFINES` | Algorithm defines an AlgorithmFunction. |
| `HAS_REPRESENTATION` | DataStructure has a specific memory representation. |
| `APPLIES_TO` | Optimization applies to an Algorithm. |
| `IMPLEMENTED_IN` | Optimization is implemented in a Framework. |
| `RUNS_ALGORITHM` | Experiment runs an Algorithm. |
| `ON_FRAMEWORK` | Experiment is performed on a Framework. |
| `ON_DATASET` | Experiment uses a Dataset. |
| `ON_HARDWARE` | Experiment runs on Hardware. |
| `USES_OPTIMIZATION` | Experiment uses an Optimization. |
| `PROPOSES` | Paper/Framework proposes an Algorithm/Abstraction/Optimization. |
| `EVALUATES` | Paper/Framework evaluates an Algorithm/Dataset. |
| `USES_DATASET` | Paper/Framework uses a Dataset. |
| `IMPLEMENTATION_OF` | Implementation code block refers to an AlgorithmFunction. |
| `PART_OF` | Implementation is part of a Framework. |

---

## How to Add New Nodes Coherently

To avoid duplicate nodes (e.g., adding `BFS` when a similar node already exists), always use the **`MERGE`** strategy in Cypher.

### 1. Identify the Unique Key
Most nodes use the `name` property as their unique identifier.

### 2. Use the Idempotent Pattern
Instead of `CREATE`, use `MERGE`. This will check if a node with that name already exists. If it does, it will update it; otherwise, it will create a new one.

```cypher
// Coherent addition pattern
MERGE (n:Algorithm {name: "Breadth-First Search"})
ON CREATE SET 
    n.complexity = "O(V + E)", 
    n.description = "Traverses graph level by level.",
    n.category = "traversal"
ON MATCH SET 
    n.last_updated = timestamp()
RETURN n;
```

### 3. Adding Relationships
Similarly, use `MATCH` followed by `MERGE` for relationships:

```cypher
MATCH (a:Algorithm {name: "Breadth-First Search"})
MATCH (f:Framework {name: "Ligra"})
MERGE (f)-[r:IMPLEMENTS]->(a)
RETURN r;
```

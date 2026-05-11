# Knowledge Graph Schema

This document defines the current structure and property requirements for the parallel graph knowledge graph.

---

# Node Types and Properties

| Node Label          | Property                   | Type                             | Mandatory |
| :------------------ | :------------------------- | :------------------------------- | :-------- |
| `Framework`         | `name`                     | `STRING NOT NULL`                | Yes       |
|                     | `language`                 | `STRING NOT NULL`                | Yes       |
|                     | `repository_url`           | `STRING NOT NULL`                | Yes       |
|                     | `paper_reference`          | `STRING NOT NULL`                | Yes       |
| `DataStructure`     | `directed`                 | `BOOLEAN NOT NULL`               | Yes       |
|                     | `memory_layout`            | `STRING NOT NULL`                | Yes       |
|                     | `representation_type`      | `STRING NOT NULL`                | Yes       |
|                     | `format`                   | `STRING NOT NULL`                | Yes       |
|                     | `weighted`                 | `BOOLEAN NOT NULL`               | Yes       |
| `Abstraction`       | `name`                     | `STRING NOT NULL`                | Yes       |
|                     | `callback_signature`       | `STRING NOT NULL`                | Yes       |
|                     | `description`              | `STRING NOT NULL`                | Yes       |
|                     | `parameters`               | `STRING NOT NULL`                | Yes       |
| `Algorithm`         | `name`                     | `STRING NOT NULL`                | Yes       |
|                     | `description`              | `STRING NOT NULL`                | Yes       |
|                     | `complexity`               | `STRING NOT NULL`                | Yes       |
|                     | `category`                 | `STRING NOT NULL`                | Yes       |
|                     | `space_complexity`         | `STRING NOT NULL`                | No        |
|                     | `output`                   | `STRING NOT NULL`                | No        |
| `AlgorithmVariant`  | `language`                 | `STRING NOT NULL`                | Yes       |
|                     | `complexity`               | `STRING NOT NULL`                | Yes       |
|                     | `applicability_conditions` | `STRING NOT NULL`                | Yes       |
|                     | `variant_name`             | `STRING NOT NULL`                | Yes       |
|                     | `key_idea`                 | `STRING NOT NULL`                | Yes       |
|                     | `code_snippet`             | `STRING NOT NULL`                | Yes       |
| `AlgorithmFunction` | `side_effects`             | `STRING NOT NULL`                | Yes       |
|                     | `signature`                | `STRING NOT NULL`                | Yes       |
|                     | `purpose`                  | `STRING NOT NULL`                | Yes       |
| `Optimization`      | `description`              | `STRING NOT NULL`                | Yes       |
|                     | `trigger_condition`        | `STRING NOT NULL`                | Yes       |
|                     | `overhead`                 | `STRING NOT NULL`                | Yes       |
|                     | `benefit`                  | `STRING NOT NULL`                | Yes       |
|                     | `example`                  | `STRING NOT NULL`                | No        |
| `Dataset`           | `directed`                 | `BOOLEAN NOT NULL`               | Yes       |
|                     | `nodes`                    | `INTEGER NOT NULL`               | Yes       |
|                     | `source`                   | `STRING NOT NULL`                | Yes       |
|                     | `edges`                    | `INTEGER NOT NULL`               | Yes       |
|                     | `graph_type`               | `STRING NOT NULL`                | Yes       |
| `Hardware`          | `compiler`                 | `STRING NOT NULL`                | Yes       |
|                     | `cores`                    | `INTEGER NOT NULL`               | Yes       |
|                     | `memory`                   | `STRING NOT NULL`                | Yes       |
|                     | `cpu_gpu`                  | `STRING NOT NULL`                | Yes       |
|                     | `architecture`             | `STRING NOT NULL`                | Yes       |
| `Experiment`        | `thread_count`             | `INTEGER NOT NULL`               | Yes       |
|                     | `compiler_flags`           | `STRING NOT NULL`                | Yes       |
| `Implementation`    | `language`                 | `STRING NOT NULL`                | Yes       |
|                     | `repository`               | `STRING NOT NULL`                | Yes       |
|                     | `function_name`            | `STRING NOT NULL`                | Yes       |
|                     | `file_path`                | `STRING NOT NULL`                | Yes       |
| `Paper`             | `year`                     | `INTEGER NOT NULL`               | Yes       |
|                     | `contribution_summary`     | `STRING NOT NULL`                | Yes       |
|                     | `title`                    | `STRING NOT NULL`                | Yes       |
|                     | `authors`                  | `LIST<STRING NOT NULL> NOT NULL` | Yes       |
|                     | `doi`                      | `STRING NOT NULL`                | Yes       |

---

# Relationships

| Relationship Type    | Description                                                               |
| :------------------- | :------------------------------------------------------------------------ |
| `IMPLEMENTS`         | A framework or implementation implements an algorithm.                    |
| `PROVIDES`           | A framework provides an abstraction or interface.                         |
| `USES`               | A framework, algorithm, or abstraction uses another entity.               |
| `HAS_VARIANT`        | An algorithm has one or more variants.                                    |
| `USES_STRUCTURE`     | An algorithm or abstraction uses a data structure.                        |
| `DEFINES`            | An algorithm defines an algorithm function.                               |
| `HAS_REPRESENTATION` | A data structure has a specific representation.                           |
| `APPLIES_TO`         | An optimization applies to an algorithm or algorithm variant.             |
| `IMPLEMENTED_IN`     | An optimization is implemented in a framework.                            |
| `RUNS_ALGORITHM`     | An experiment executes an algorithm.                                      |
| `ON_FRAMEWORK`       | An experiment is performed on a framework.                                |
| `ON_DATASET`         | An experiment uses a dataset.                                             |
| `ON_HARDWARE`        | An experiment runs on hardware.                                           |
| `USES_OPTIMIZATION`  | An experiment uses an optimization.                                       |
| `PROPOSES`           | A paper or framework proposes an algorithm, abstraction, or optimization. |
| `EVALUATES`          | A paper or framework evaluates an algorithm or dataset.                   |
| `IMPLEMENTATION_OF`  | An implementation corresponds to a specific algorithm function.           |
| `PART_OF`            | An implementation is part of a framework.                                 |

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

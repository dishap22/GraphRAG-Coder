# Knowledge Graph Data

This directory is intended for sharing and storing exported Neo4j local knowledge graphs in JSON format. 

Since local Neo4j graphs avoid node limits, you can export your entire constructed graph using APOC procedures and store the `.json` files here. 

This makes it easy to share the graph structure and data back and forth without losing the relationships or context needed for the GraphRAG models.

## How to use

1. Export your Neo4j Graph to a JSON file (e.g. `graph_export.json`).
2. Place the file within this `data/knowledge_graph/` directory.
3. Ensure the project configuration points the `Neo4jRetriever` component to load or reference the appropriate export file when needed.

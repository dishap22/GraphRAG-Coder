import json
import os
from typing import List, Dict, Any
from core.interfaces import Retriever

class Neo4jRetriever(Retriever):
    """
    A concrete implementation of Retriever that connects to a Neo4j Knowledge Graph.
    Uses RAG to find relevant papers, algorithms, or snippets for the given prompt.
    
    Loads exported JSON files into memory instead to bypass local node limits.
    """
    def __init__(self, uri: str = "bolt://localhost:7687", user: str = "neo4j", password: str = "password"):
        self.uri = uri
        self.user = user
        self.password = password
        print(f"Initializing Neo4jRetriever (in-memory mode for JSON mappings)")
        
        # Load local ligra.json
        self.knowledge_base = []
        filepath = os.path.join("data", "knowledge_graph", "ligra.json")
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Parse Neo4j export structure
                for record in data:
                    fields = record.get('_fields', [])
                    for field in fields:
                        if isinstance(field, dict) and 'labels' in field and 'properties' in field:
                            labels = field['labels']
                            props = field['properties']
                            self.knowledge_base.append({
                                'labels': labels,
                                'properties': props
                            })
        except Exception as e:
            print(f"Warning: Failed to load {filepath}. Error: {e}")

    def retrieve(self, query: str) -> str:
        query_lower = query.lower()
        matched_items = []
        
        for item in self.knowledge_base:
            props = item.get('properties', {})
            name = props.get('name', '').lower()
            
            # 1. Exact name match inside query
            if name and name in query_lower:
                matched_items.append(item)
                continue
                
            # If it's a core abstraction, we might want to include it often for OpenMP ligra graph
            labels = item.get('labels', [])
            if 'Abstraction' in labels:
                # Include abstractions if the prompt mentions graph, ligra, or openmp
                if "parallel" in query_lower or "graph" in query_lower or "ligra" in query_lower or name in query_lower:
                    if item not in matched_items:
                        matched_items.append(item)
                        
        if not matched_items:
            return "Relevant snippet: Ensure OpenMP is used appropriately with #pragma omp parallel for syntax for loop parallelization."

        context_lines = ["Here is relevant graph knowledge (Abstractions and Algorithms) to use for your OpenMP code:"]
        
        # Remove duplicates
        unique_matches = []
        seen_names = set()
        for m in matched_items:
            n = m.get('properties', {}).get('name')
            if n not in seen_names:
                unique_matches.append(m)
                seen_names.add(n)
                
        for match in unique_matches:
            props = match['properties']
            labels = match.get('labels', [])
            label_str = labels[0] if labels else "Graph Node"
            
            name = props.get('name', 'Unknown')
            desc = props.get('description', '')
            signature = props.get('callback_signature', '')
            complex_str = props.get('complexity', '')
            
            ctx = f"- [{label_str}] {name}: {desc}"
            if signature:
                ctx += f" Signature: `{signature}`"
            if complex_str:
                ctx += f" Complexity: {complex_str}"
            context_lines.append(ctx)
            
        context_lines.append("Remember to generate standard C/C++ OpenMP parallel code incorporating these structures where appropriate.")
        return "\n".join(context_lines)

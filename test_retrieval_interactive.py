import sys
import os

# Add current directory to path if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from impl.retrieval.neo4j_retriever import Neo4jRetriever

def main():
    print("Initializing Neo4jRetriever...")
    try:
        retriever = Neo4jRetriever()
    except Exception as e:
        print(f"Failed to initialize retriever: {e}")
        return

    if not retriever.driver:
        print("Neo4j driver is not connected. Make sure Neo4j is running and your .env credentials are correct.")
        return

    query = "parallel graph processing algorithms using openmp"
    print(f"\n{'='*50}\nQuery: '{query}'\n{'='*50}")
    
    print("\n--- Raw Nodes & Metadata ---")
    # We can inspect the nodes returned by the strategy directly
    # Since we set self.strategies to [HybridRetrievalStrategy(...)], we get the top strategy
    hybrid_strategy = retriever.strategies[0]
    
    try:
        nodes = hybrid_strategy.retrieve(query, retriever.driver)
        
        if not nodes:
            print("No nodes retrieved.")
        else:
            for i, node in enumerate(nodes[:10]):  # display top 10
                print(f"Rank {i+1}: Node {node.id} ({node.properties.get('name', 'Unknown')})")
                print(f"  Labels  : {node.labels}")
                print(f"  Score   : {node.score:.4f}")
                print(f"  Metadata: {node.retrieval_metadata}")
                print("-" * 30)
                
    except Exception as e:
        print(f"Error during node retrieval: {e}")

    print("\n\n--- Standard Retriever Output ---")
    try:
        formatted_context = retriever.retrieve(query)
        print(formatted_context)
    except Exception as e:
        print(f"Error during formatting: {e}")

if __name__ == "__main__":
    main()

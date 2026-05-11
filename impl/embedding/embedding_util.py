import os
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Load environment variables (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
load_dotenv()

URI = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# BAAI/bge-small-en-v1.5 has 384 dimensions and ranks high on MTEB.
MODEL_NAME = 'BAAI/bge-small-en-v1.5'

def main():
    print(f"Loading {MODEL_NAME} model. This will use your RTX 3060 if PyTorch with CUDA is available...")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded successfully.")

    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

    try:
        with driver.session() as session:
            # We process Algorithm as an example. Other nodes can be processed similarly.
            print("Fetching Algorithm nodes from Neo4j...")
            records = session.run("""
                MATCH (n:Algorithm)
                RETURN elementId(n) AS id, 
                       coalesce(n.name, '') + '. ' + 
                       coalesce(n.description, '') + '. Category: ' + 
                       coalesce(n.category, '') AS text
            """).data()

            if not records:
                print("No Algorithm nodes found.")
                return

            print(f"Generating embeddings for {len(records)} Algorithm nodes...")
            updates = []
            for record in records:
                text = record["text"]
                # model.encode automatically handles moving data to GPU and back
                embedding = model.encode(text).tolist()
                updates.append({"id": record["id"], "embedding": embedding})

            print("Writing embeddings back to Neo4j...")
            session.run("""
                UNWIND $updates AS update
                MATCH (n:Algorithm) WHERE elementId(n) = update.id
                CALL db.create.setNodeVectorProperty(n, 'embedding', update.embedding)
            """, updates=updates)
            
            print("Embeddings updated successfully.")
            
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        driver.close()

if __name__ == "__main__":
    main()

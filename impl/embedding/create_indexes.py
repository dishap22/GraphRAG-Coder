import os
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def create_indexes():
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    try:
        with driver.session() as session:
            print("Creating Vector Index for Algorithm nodes...")
            session.run("""
                CREATE VECTOR INDEX algorithm_embeddings IF NOT EXISTS
                FOR (n:Algorithm) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)
            
            print("Creating Vector Index for AlgorithmVariant nodes...")
            session.run("""
                CREATE VECTOR INDEX variant_embeddings IF NOT EXISTS
                FOR (n:AlgorithmVariant) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)
            
            print("Creating Vector Index for Abstraction nodes...")
            session.run("""
                CREATE VECTOR INDEX abstraction_embeddings IF NOT EXISTS
                FOR (n:Abstraction) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)
            
            print("Creating Vector Index for Optimization nodes...")
            session.run("""
                CREATE VECTOR INDEX optimization_embeddings IF NOT EXISTS
                FOR (n:Optimization) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)

            print("Creating Vector Index for AlgorithmFunction nodes...")
            session.run("""
                CREATE VECTOR INDEX function_embeddings IF NOT EXISTS
                FOR (n:AlgorithmFunction) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)

            print("Creating Vector Index for Paper nodes...")
            session.run("""
                CREATE VECTOR INDEX paper_embeddings IF NOT EXISTS
                FOR (n:Paper) ON (n.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
            """)

            print("Creating Full-text Index for keyword search...")
            session.run("""
                CREATE FULLTEXT INDEX node_fulltext IF NOT EXISTS
                FOR (n:Algorithm|AlgorithmVariant|Abstraction|Optimization|AlgorithmFunction|Paper)
                ON EACH [n.name, n.description, n.key_idea, n.purpose, n.benefit, n.title, n.contribution_summary]
            """)
            print("Successfully created all indexes.")
    except Exception as e:
        print(f"An error occurred while creating indexes: {e}")
    finally:
        driver.close()

if __name__ == "__main__":
    create_indexes()

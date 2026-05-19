import chromadb
import os

class ChromaDBHandler:
    """
    Manages the persistent ChromaDB client, collections, and queries.
    """
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "image_store"):
        # Resolve persistent path
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # We use 'cosine' distance for our space.
        # Cosine distance in ChromaDB is 1 - Cosine Similarity, so lower distance is better.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_images(self, ids: list[str], embeddings: list[list[float]], filepaths: list[str]):
        """
        Adds or updates (upserts) image embeddings and filenames to the database.
        """
        if not ids:
            return
        
        metadatas = [{"filepath": os.path.abspath(fp)} for fp in filepaths]
        
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Upserted {len(ids)} items into ChromaDB.")

    def query_images(self, text_embedding: list[float], top_n: int = 5) -> list[dict]:
        """
        Queries ChromaDB using the text embedding and returns the top_n closest matches.
        """
        results = self.collection.query(
            query_embeddings=[text_embedding],
            n_results=top_n
        )
        
        matches = []
        if results and results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            distances = results["distances"][0] if "distances" in results and results["distances"] else [1.0] * len(ids)
            metadatas = results["metadatas"][0] if "metadatas" in results and results["metadatas"] else [{}] * len(ids)
            
            for idx in range(len(ids)):
                # Calculate cosine similarity: 1.0 - Cosine Distance
                # Smaller distance = higher similarity
                similarity = 1.0 - distances[idx]
                matches.append({
                    "id": ids[idx],
                    "filepath": metadatas[idx].get("filepath"),
                    "similarity": similarity
                })
        
        # Sort by similarity descending
        matches.sort(key=lambda x: x["similarity"], reverse=True)
        return matches

    def count_items(self) -> int:
        """
        Returns the number of indexed documents in the collection.
        """
        return self.collection.count()

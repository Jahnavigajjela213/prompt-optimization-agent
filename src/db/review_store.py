import chromadb
from typing import List, Dict, Any, Optional
from src.config import CHROMA_PERSIST_DIRECTORY

class ReviewStore:
    def __init__(self):
        # Initialize the ChromaDB client
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIRECTORY)
        
        # Create or get the collection for storing product reviews
        self.collection = self.client.get_or_create_collection(
            name="product_reviews",
            metadata={"hnsw:space": "cosine"}
        )

    def add_reviews(self, product_id: str, reviews: List[str], metadata: Optional[List[Dict[str, Any]]] = None):
        """Store product reviews with metadata."""
        ids = [f"{product_id}_{i}_{hash(review)}" for i, review in enumerate(reviews)]
        
        if not metadata:
            metadata = [{"product_id": product_id} for _ in reviews]
        
        try:
            self.collection.upsert(
                documents=reviews,
                metadatas=metadata,
                ids=ids
            )
        except Exception as e:
            print(f"Error adding reviews to store: {e}")

    def query_reviews(self, query: str, n_results: int = 5, product_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve relevant reviews based on a query, optionally filtering by product_id."""
        try:
            if self.collection.count() == 0:
                return []
                
            where_clause = {"product_id": product_id} if product_id else None
            
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n_results, self.collection.count()),
                where=where_clause
            )
            
            reviews = []
            if results and results.get("documents") and results["documents"]:
                for idx, doc in enumerate(results["documents"][0]):
                    meta = results["metadatas"][0][idx]
                    reviews.append({
                        "content": doc,
                        "product_id": meta.get("product_id", "unknown"),
                        "metadata": meta
                    })
            return reviews
        except Exception as e:
            print(f"Error querying review store: {e}")
            return []

    def clear_reviews(self):
        """Clear all reviews from the store."""
        try:
            self.client.delete_collection("product_reviews")
            self.collection = self.client.get_or_create_collection(
                name="product_reviews",
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"Error clearing review store: {e}")

# Global instance
review_store = ReviewStore()

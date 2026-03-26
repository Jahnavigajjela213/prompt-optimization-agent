import chromadb
from typing import List, Dict, Any, Optional
from src.config import CHROMA_PERSIST_DIRECTORY

class PromptMemory:
    def __init__(self):
        # Initialize the ChromaDB client
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIRECTORY)
        
        # Create or get the collection for storing prompt experiments
        self.collection = self.client.get_or_create_collection(
            name="prompt_experiments",
            metadata={"hnsw:space": "cosine"}
        )

    def add_experiment(self, task: str, prompt: str, score: float, response: str, 
                       metrics: Dict[str, float] = None, version: int = 1, 
                       parent_id: Optional[str] = None, model_name: str = "llama-3.1-8b-instant",
                       is_best: bool = False):
        """Store a prompt experiment result with rich metadata."""
        # Use a hash of prompt and task to generate a unique ID
        doc_id = f"exp_{hash(task + prompt + str(version))}"
        
        metadata = {
            "task": task, 
            "score": score, 
            "response": response,
            "version": version,
            "parent_id": parent_id or "none",
            "model_name": model_name,
            "is_best": 1 if is_best else 0
        }
        
        # Add individual metrics to metadata
        if metrics:
            for k, v in metrics.items():
                metadata[f"metric_{k}"] = v
        
        try:
            self.collection.upsert(
                documents=[prompt],
                metadatas=[metadata],
                ids=[doc_id]
            )
        except Exception as e:
            print(f"Error adding to memory: {e}")

    def get_similar_prompts(self, task: str, n_results: int = 3, only_best: bool = False):
        """Retrieve historical prompts for similar tasks."""
        try:
            if self.collection.count() == 0:
                return []
            
            where_clause = {}
            if only_best:
                where_clause = {"is_best": 1}
                
            results = self.collection.query(
                query_texts=[task],
                n_results=n_results,
                where=where_clause if where_clause else None
            )
            
            history = []
            if results and results.get("documents") and results["documents"]:
                for idx, doc in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][idx]
                    history.append({
                        "prompt": doc,
                        "task": metadata.get("task", ""),
                        "score": metadata.get("score", 0),
                        "response": metadata.get("response", ""),
                        "version": metadata.get("version", 1),
                        "model_name": metadata.get("model_name", "unknown"),
                        "metrics": {k.replace("metric_", ""): v for k, v in metadata.items() if k.startswith("metric_")}
                    })
            return history
        except Exception as e:
            print(f"Error retrieving from memory: {e}")
            return []

# Global instance
prompt_memory = PromptMemory()

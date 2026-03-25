import re
from typing import List, Dict, Any, Optional
from src.db.review_store import review_store


class RetrievalAgent:
    """RAG Retrieval Agent – retrieves relevant product reviews from ChromaDB vector store."""

    # Common stopwords to filter from keywords
    STOPWORDS = {
        "the", "is", "it", "and", "a", "an", "of", "to", "in", "for",
        "on", "with", "this", "that", "but", "not", "are", "was", "i",
        "my", "its", "be", "at", "by", "from", "very", "so", "has",
        "have", "they", "we", "you", "he", "she", "as", "or", "if"
    }

    def __init__(self):
        self.store = review_store

    def retrieve(self, query: str, n_results: int = 5, product_id: str = None) -> List[str]:
        """Fetch relevant reviews for a given query."""
        results = self.store.query_reviews(query, n_results=n_results, product_id=product_id)
        return [r["content"] for r in results]

    def retrieve_with_meta(self, query: str, n_results: int = 5, product_id: str = None) -> Dict[str, Any]:
        """
        Retrieve reviews along with metadata (count, keywords, product_ids).
        Returns a dict with: reviews, count, keywords, product_ids
        """
        results = self.store.query_reviews(query, n_results=n_results, product_id=product_id)
        reviews = [r["content"] for r in results]
        product_ids = list({r.get("product_id", "unknown") for r in results})

        keywords = self._extract_keywords(reviews)

        return {
            "reviews": reviews,
            "count": len(reviews),
            "keywords": keywords,
            "product_ids": product_ids,
        }

    def _extract_keywords(self, reviews: List[str]) -> List[str]:
        """Extract meaningful keywords from a list of review texts."""
        all_words: Dict[str, int] = {}
        for review in reviews:
            words = re.findall(r"\b[a-zA-Z]{4,}\b", review.lower())
            for w in words:
                if w not in self.STOPWORDS:
                    all_words[w] = all_words.get(w, 0) + 1
        # Sort by frequency, return top 10
        sorted_words = sorted(all_words.items(), key=lambda x: x[1], reverse=True)
        return [w for w, _ in sorted_words[:10]]

    def detect_product(self, query: str) -> Optional[str]:
        """Analyze query to detect product type."""
        query_lower = query.lower()
        if "iphone" in query_lower: return "iphone_15_pro"
        if "mouse" in query_lower: return "gaming_mouse"
        if "laptop" in query_lower: return "laptop"
        return None

    def get_review_context(self, reviews: List[str]) -> str:
        """Format retrieved reviews into a single context string."""
        if not reviews:
            return "No relevant reviews found."
        context = "Relevant Product Reviews:\n"
        for i, review in enumerate(reviews, 1):
            context += f"{i}. {review}\n"
        return context

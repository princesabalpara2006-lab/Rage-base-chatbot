from typing import List, Tuple
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

class DocumentRetriever:
    """Retriever that fetches relevant document chunks and applies a similarity threshold filter."""
    
    def __init__(self, vector_store: FAISS, k: int = 5, distance_threshold: float = 1.8):
        self.vector_store = vector_store
        self.k = k
        self.distance_threshold = distance_threshold

    def retrieve(self, query: str) -> List[Document]:
        """Retrieves documents that meet the similarity threshold criteria.
        
        If the closest document's L2 distance exceeds the distance_threshold,
        it returns an empty list (meaning no relevant content was found).
        """
        # FAISS returns (doc, L2_distance) where lower distance = higher similarity
        results: List[Tuple[Document, float]] = self.vector_store.similarity_search_with_score(
            query, k=self.k
        )
        
        if not results:
            return []
            
        # Check if the closest document is within the distance threshold
        best_doc, best_distance = results[0]
        if best_distance > self.distance_threshold:
            return []
            
        # Filter all retrieved documents that meet the threshold
        filtered_docs = [doc for doc, dist in results if dist <= self.distance_threshold]
        return filtered_docs

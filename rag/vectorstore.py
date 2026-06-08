import os
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rag.embeddings import EmbeddingModel

class VectorStoreManager:
    """Manages the creation, saving, and loading of the FAISS vector database."""
    
    def __init__(self, persist_dir: str = "faiss_db"):
        self.persist_dir = persist_dir
        self.embeddings_wrapper = EmbeddingModel()
        self.embeddings = self.embeddings_wrapper.get_embeddings()

    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """Creates a FAISS vector store from a list of Document chunks."""
        vector_store = FAISS.from_documents(documents, self.embeddings)
        return vector_store

    def save_vector_store(self, vector_store: FAISS, folder_name: str = "faiss_index") -> None:
        """Saves the FAISS index to the local filesystem."""
        path = os.path.join(self.persist_dir, folder_name)
        os.makedirs(self.persist_dir, exist_ok=True)
        vector_store.save_local(path)

    def load_vector_store(self, folder_name: str = "faiss_index") -> FAISS:
        """Loads a FAISS index from the local filesystem."""
        path = os.path.join(self.persist_dir, folder_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index not found at: {path}")
        return FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)

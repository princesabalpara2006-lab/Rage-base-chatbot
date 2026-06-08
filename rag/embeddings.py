from langchain_community.embeddings import HuggingFaceEmbeddings

class EmbeddingModel:
    """Wrapper class for Hugging Face Sentence Transformers embeddings."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
    def get_embeddings(self):
        """Returns the HuggingFaceEmbeddings instance."""
        return self.embeddings

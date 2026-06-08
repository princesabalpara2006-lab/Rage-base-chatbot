from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentSplitter:
    """Splitter to divide document text into smaller, overlapping chunks."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True
        )
        
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits documents into smaller chunks while preserving metadata."""
        return self.splitter.split_documents(documents)

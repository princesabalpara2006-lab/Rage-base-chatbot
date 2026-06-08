import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from pptx import Presentation

class DocumentLoader:
    """Loader to parse PDF and PowerPoint files into LangChain Document objects."""
    
    @staticmethod
    def load_document(file_path: str) -> List[Document]:
        """Loads a document and returns a list of Document objects with metadata."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".pdf":
            return DocumentLoader._load_pdf(file_path)
        elif ext in [".pptx", ".ppt"]:
            return DocumentLoader._load_pptx(file_path)
        else:
            raise ValueError("Only PDF and PPT/PPTX files are supported.")

    @staticmethod
    def _load_pdf(file_path: str) -> List[Document]:
        """Loads a PDF file and adjusts page numbers to be 1-indexed in metadata."""
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        # Ensure metadata has unified page reference
        for doc in docs:
            # PyPDFLoader pages are 0-indexed, normalize to 1-indexed
            page = doc.metadata.get("page", 0) + 1
            doc.metadata["page"] = page
            doc.metadata["source"] = os.path.basename(file_path)
            doc.metadata["file_type"] = "pdf"
            
        return docs

    @staticmethod
    def _load_pptx(file_path: str) -> List[Document]:
        """Loads a PPTX file and returns a list of Document objects (one per slide)."""
        docs = []
        try:
            prs = Presentation(file_path)
        except Exception as e:
            # If it's a legacy .ppt file or corrupted, python-pptx will fail.
            raise ValueError(
                f"Failed to parse PowerPoint file: {str(e)}. "
                "Please verify the file and ensure it is in .pptx format."
            )
            
        filename = os.path.basename(file_path)
        
        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_text_parts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text_parts.append(shape.text.strip())
            
            slide_text = "\n".join(slide_text_parts)
            if slide_text.strip():
                metadata = {
                    "source": filename,
                    "slide": slide_num,
                    "file_type": "pptx"
                }
                docs.append(Document(page_content=slide_text, metadata=metadata))
                
        return docs

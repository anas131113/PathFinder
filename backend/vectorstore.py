import os
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader


class VectorStoreManager:
    """
    Manages per-session FAISS vector stores.
    Uses HuggingFace sentence-transformers for embeddings — free, runs locally,
    no API key required. Model: all-MiniLM-L6-v2 (fast, lightweight, high quality).
    """

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.stores: dict = {}
        self.raw_texts: dict = {}
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_pdf(self, pdf_path: str, session_id: str) -> List:
        """
        Parse a PDF file, split into chunks, embed, and store in FAISS.
        Returns the list of document chunks.
        Raises ValueError if the PDF is empty or unreadable.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        loader = PyMuPDFLoader(pdf_path)
        documents = loader.load()

        if not documents:
            raise ValueError("The PDF could not be parsed — it may be empty, scanned without OCR, or corrupted.")

        # Filter out chunks with no meaningful content
        chunks = self.text_splitter.split_documents(documents)
        chunks = [c for c in chunks if len(c.page_content.strip()) > 30]

        if not chunks:
            raise ValueError("No readable text found in the PDF. Please ensure the PDF contains selectable text (not a scanned image).")

        self.raw_texts[session_id] = chunks
        self.stores[session_id] = FAISS.from_documents(chunks, self.embeddings)
        return chunks

    def get_cv_text(self, session_id: str) -> List:
        """Return stored document chunks for a session."""
        return self.raw_texts.get(session_id, [])

    def similarity_search(self, query: str, session_id: str, k: int = 5) -> List:
        """
        Perform a semantic similarity search against the session's vector store.
        Returns the top-k most relevant chunks.
        """
        if session_id not in self.stores:
            return []
        try:
            return self.stores[session_id].similarity_search(query, k=k)
        except Exception:
            # Fallback: return raw text chunks if similarity search fails
            return self.raw_texts.get(session_id, [])[:k]

    def has_cv(self, session_id: str) -> bool:
        """Check whether a CV has been loaded for this session."""
        return session_id in self.stores

    def clear_session(self, session_id: str):
        """Remove all data associated with a session."""
        self.stores.pop(session_id, None)
        self.raw_texts.pop(session_id, None)

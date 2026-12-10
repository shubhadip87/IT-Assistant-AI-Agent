"""Split source documents into overlapping, citation-aware text chunks."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Recursively split text on paragraph, line, and character boundaries with overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    text = (text or "").strip()
    if not text:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return splitter.split_text(text)


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Create chunks while preserving each document's citation metadata."""
    chunks = []
    for doc in documents:
        for i, chunk in enumerate(split_text(doc["text"])):
            meta = {k: v for k, v in doc.items() if k not in {"text", "path"}}  # keep citation metadata
            chunks.append({**meta, "text": chunk, "chunk": i})
    return chunks

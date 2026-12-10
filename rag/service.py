"""Provide a shared retriever instance and an index-rebuild entry point."""

import threading
from rag.hybrid_retriever import HybridRetriever

_instance = None
_lock = threading.Lock()


def get_retriever():
    """Return the process-wide retriever, creating it on first use."""
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = HybridRetriever()
    return _instance


def rebuild_index():
    """Reload knowledge documents and rebuild the search indexes."""
    get_retriever().refresh()

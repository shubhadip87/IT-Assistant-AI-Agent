"""Lexical document search using BM25."""

import re
import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*")


def tokenize(text: str) -> list[str]:
    """Return lowercase word-like tokens for BM25 indexing and queries."""
    return [t.lower() for t in _TOKEN.findall(text or "")]


class BM25Retriever:
    """Search document text by lexical relevance."""

    def __init__(self, documents: list[dict]):
        """Build a BM25 index from documents containing a `text` field."""
        self.documents = documents
        self.index = BM25Okapi([tokenize(d["text"]) for d in documents])

    def search(self, query: str, k: int) -> list[int]:
        """Return up to `k` matching document indexes, best-scoring first."""
        scores = self.index.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]

"""Combine FAISS semantic search and BM25 keyword search for knowledge retrieval."""

import hashlib
import json
import threading
from pathlib import Path
from config import VECTOR_STORE_PATH, OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS, MIN_RELEVANCE_SCORE
from rag.document_loader import load_documents
from rag.chunking import chunk_documents
from rag.embeddings import get_embeddings
from rag.vector_store import FaissVectorStore
from rag.bm25_retriever import BM25Retriever

_RRF_K = 60


class HybridRetriever:
    """OpenAI embeddings + FAISS semantic search + BM25 lexical search + RRF fusion."""

    def __init__(self, embedder=None):
        """Load a compatible index or build one using the provided embedder."""
        # An embedder can be injected (used by the offline tests); default is OpenAI.
        self.embedder = embedder or get_embeddings()
        self.documents = []
        self.vector_store = None
        self.bm25 = None
        self.lock = threading.RLock()
        self.refresh()

    def _fingerprint(self, docs):
        """Return a hash that changes when the model or source documents change."""
        raw = OPENAI_EMBEDDING_MODEL + str(OPENAI_EMBEDDING_DIMENSIONS) + json.dumps(docs, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def refresh(self):
        """Load current source documents and refresh the semantic and lexical indexes."""
        with self.lock:
            docs = chunk_documents(load_documents())
            fingerprint = self._fingerprint(docs)
            folder = Path(VECTOR_STORE_PATH)
            folder.mkdir(parents=True, exist_ok=True)
            index_path, meta_path = folder / "knowledge.faiss", folder / "documents.json"
            if index_path.exists() and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta.get("fingerprint") == fingerprint:
                        self.documents = meta["documents"]
                        self.vector_store = FaissVectorStore.load(index_path)
                        self.bm25 = BM25Retriever(self.documents)
                        return
                except Exception:
                    pass
            vectors = self.embedder.embed_documents([d["text"] for d in docs])
            store = FaissVectorStore(len(vectors[0]))
            store.add(vectors)
            temp_index = folder / "knowledge.tmp.faiss"
            temp_meta = folder / "documents.tmp.json"
            store.save(temp_index)
            temp_meta.write_text(json.dumps({"fingerprint": fingerprint, "documents": docs}, ensure_ascii=False), encoding="utf-8")
            temp_index.replace(index_path)
            temp_meta.replace(meta_path)
            self.documents, self.vector_store = docs, store
            self.bm25 = BM25Retriever(docs)

    def search(self, query: str, top_k: int = 4, min_score: float | None = None) -> list[dict]:
        """Hybrid search. Only chunks whose cosine similarity to the query is at least `min_score`
        are returned, so an off-topic question yields [] instead of the "least bad" articles.
        Each result includes citation metadata, cosine similarity, and its hybrid rank score."""
        if not query.strip():
            return []
        threshold = MIN_RELEVANCE_SCORE if min_score is None else min_score
        with self.lock:
            candidate_k = min(max(top_k * 3, 8), len(self.documents))
            qvec = self.embedder.embed_query(query)
            _scores, vector_ids = self.vector_store.search(qvec, candidate_k)
            bm25_ids = self.bm25.search(query, candidate_k)
            fused = {}
            for rank, idx in enumerate(vector_ids[0], 1):
                if idx >= 0:
                    fused[int(idx)] = fused.get(int(idx), 0) + 1 / (_RRF_K + rank)
            for rank, idx in enumerate(bm25_ids, 1):
                fused[idx] = fused.get(idx, 0) + 1 / (_RRF_K + rank)
            results = []
            for i in sorted(fused, key=fused.get, reverse=True)[:top_k]:
                score = self.vector_store.similarity(qvec, i)
                if score >= threshold:
                    results.append({**self.documents[i], "score": round(score, 4),
                                    "hybrid_score": round(fused[i], 6)})
            return results

"""FAISS-backed cosine-similarity search for normalized embedding vectors."""

import faiss
import numpy as np


class FaissVectorStore:
    """Store vectors in a FAISS inner-product index as cosine similarities."""

    def __init__(self, dimension: int):
        """Create an empty index for vectors of the given dimension."""
        self.index = faiss.IndexFlatIP(dimension)

    def add(self, vectors: list[list[float]]):
        """Normalize and add embedding vectors to the index."""
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2:
            raise ValueError("Expected a 2D embedding matrix")
        faiss.normalize_L2(matrix)
        self.index.add(matrix)

    def search(self, vector: list[float], k: int):
        """Return the top `k` vector scores and their index positions."""
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        return self.index.search(query, k)

    def similarity(self, vector: list[float], idx: int) -> float:
        """Cosine similarity between the query and the stored vector at position idx."""
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        return float(np.dot(query[0], self.index.reconstruct(int(idx))))

    def save(self, path):
        """Write the FAISS index to `path`."""
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path):
        """Load a FAISS index previously written by `save`."""
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path))
        return obj

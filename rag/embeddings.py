"""Create the OpenAI embedding client used by the retriever."""

from langchain_openai import OpenAIEmbeddings
from config import OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS


def get_embeddings() -> OpenAIEmbeddings:
    """Create a client using the model and dimensions from configuration."""
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, dimensions=OPENAI_EMBEDDING_DIMENSIONS)

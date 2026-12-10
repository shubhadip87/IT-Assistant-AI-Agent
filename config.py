"""Load application settings from environment variables and the local .env file."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_EMBEDDING_DIMENSIONS = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))

DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT_DIR / "database" / "it_support.db")))
CHECKPOINT_PATH = Path(os.getenv("CHECKPOINT_PATH", str(ROOT_DIR / "database" / "checkpoints.db")))
KNOWLEDGE_BASE_PATH = Path(os.getenv("KNOWLEDGE_BASE_PATH", str(ROOT_DIR / "knowledge_base")))
VECTOR_STORE_PATH = Path(os.getenv("VECTOR_STORE_PATH", str(ROOT_DIR / "database" / "faiss_openai")))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "140"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "4"))

# --- Grounding / guardrails -------------------------------------------------
# Minimum cosine similarity (0-1) between the question and a knowledge-base chunk for the chunk
# to count as relevant. Below this the assistant answers "not available" instead of guessing.
# Calibrate with:  python check_retrieval.py "your question"
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.30"))
MAX_INPUT_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "1500"))
# Shown in "not available" replies. Taken from the knowledge-base PDFs.
SERVICE_DESK_CONTACT = os.getenv("SERVICE_DESK_CONTACT", "helpdesk@example.com or ext. 5000")
# Employee-ID sign-in: failed attempts allowed per browser session, and lock time in seconds.
MAX_ID_ATTEMPTS = int(os.getenv("MAX_ID_ATTEMPTS", "3"))
ID_LOCKOUT_SECONDS = int(os.getenv("ID_LOCKOUT_SECONDS", "300"))

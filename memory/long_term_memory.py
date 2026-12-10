"""Consent-based, user-scoped long-term memory stored in SQLite.

Only save a fact when the user explicitly starts a message with 'Remember that'.
This prototype intentionally does not save passwords, API keys, health data or other secrets.
"""
import re
from datetime import datetime, timezone
from database.db import get_connection

SENSITIVE = re.compile(r"\b(password|passcode|secret|api[_ -]?key|token|credit card|ssn|social security)\b", re.I)


def save_memory(user_id: str, memory_text: str, memory_type: str = "preference") -> tuple[bool, str]:
    """Save an explicitly approved, non-sensitive fact for one user."""
    user_id = (user_id or "").strip().upper()
    memory_text = (memory_text or "").strip()
    if not user_id:
        return False, "Sign in with your Employee ID before saving memory."
    if len(memory_text) < 5 or len(memory_text) > 500:
        return False, "Memory must be between 5 and 500 characters."
    if SENSITIVE.search(memory_text):
        return False, "I can't save passwords, secrets, API keys or similarly sensitive information."
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute("""INSERT INTO user_memories(user_id,memory_text,memory_type,created_at,updated_at)
                        VALUES(?,?,?,?,?) ON CONFLICT(user_id,memory_text)
                        DO UPDATE SET updated_at=excluded.updated_at""",
                     (user_id, memory_text, memory_type, now, now))
    return True, "I'll remember that for future conversations."


def list_memories(user_id: str, limit: int = 20) -> list[dict]:
    """Return the user's most recently updated saved facts."""
    with get_connection() as conn:
        rows = conn.execute("SELECT memory_id, memory_text, memory_type, created_at FROM user_memories WHERE user_id=? ORDER BY updated_at DESC LIMIT ?",
                            ((user_id or "").strip().upper(), limit)).fetchall()
        return [dict(r) for r in rows]


def retrieve_memory_context(user_id: str, limit: int = 8) -> str:
    """Format saved facts as context for the current agent turn."""
    memories = list_memories(user_id, limit)
    if not memories:
        return "No saved long-term user memories."
    return "\n".join(f"- {m['memory_text']}" for m in memories)


def forget_memories(user_id: str, contains: str = "") -> int:
    """Delete all of a user's memories or only those containing a phrase."""
    with get_connection() as conn:
        if contains.strip():
            cur = conn.execute("DELETE FROM user_memories WHERE user_id=? AND LOWER(memory_text) LIKE ?",
                               ((user_id or "").strip().upper(), f"%{contains.strip().lower()}%"))
        else:
            cur = conn.execute("DELETE FROM user_memories WHERE user_id=?", ((user_id or "").strip().upper(),))
        return cur.rowcount

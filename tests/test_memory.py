import pytest
import database.db as db
from memory.long_term_memory import (
    forget_memories,
    list_memories,
    retrieve_memory_context,
    save_memory,
)


@pytest.fixture
def memory_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "memory.db")
    db.init_db()


def test_user_memory_is_scoped_persistent_and_deletable(memory_database):
    ok, _ = save_memory("EMP1024", "I prefer concise troubleshooting steps")
    assert ok
    assert any("concise" in x["memory_text"] for x in list_memories("EMP1024"))
    assert not any("concise" in x["memory_text"] for x in list_memories("EMP1025"))
    assert "concise troubleshooting" in retrieve_memory_context("EMP1024")
    assert forget_memories("EMP1024", "concise") == 1
    assert not list_memories("EMP1024")


def test_sensitive_memory_is_rejected(memory_database):
    ok, message = save_memory("EMP1024", "My password is abc123")
    assert not ok
    assert "can't save" in message

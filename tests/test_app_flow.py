"""Drives the real Streamlit app (app.py) with Streamlit's AppTest harness and a scripted model."""
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from streamlit.testing.v1 import AppTest

import database.db as db
import rag.hybrid_retriever as hr
import tools.knowledge_search as ks
from agent import graph as g
from tests.fakes import FakeEmbedder, FakeChat
from agent.responses import OUT_OF_SCOPE_MESSAGE
from agent.graph import checkpointer


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(hr, "VECTOR_STORE_PATH", tmp_path / "faiss")
    monkeypatch.setattr(hr, "MIN_RELEVANCE_SCORE", 0.15)
    retriever = hr.HybridRetriever(embedder=FakeEmbedder())
    monkeypatch.setattr(ks, "get_retriever", lambda: retriever)
    fake = FakeChat("it_support")
    monkeypatch.setattr(g, "llm", fake)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    at.fake = fake
    return at


def say(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


def transcript(at):
    return [(m.name, m.markdown[0].value) for m in at.chat_message]


def sidebar_text(at):
    return " ".join(c.value for c in at.sidebar.caption)


def test_no_dropdowns_anymore(chat):
    assert len(chat.selectbox) == 0 and len(chat.radio) == 0
    assert "Not signed in" in sidebar_text(chat)


def test_first_question_asks_for_employee_id_then_answers_it(chat):
    say(chat, "Outlook is not syncing on my phone")
    assert "Employee ID" in transcript(chat)[-1][1]
    assert chat.fake.calls == []                                 # nothing sent to the model before sign-in
    assert chat.session_state["user_id"] is None

    say(chat, "emp005")
    assert chat.session_state["user_id"] == "EMP005"
    names = [m for _r, m in transcript(chat)]
    assert any("verified" in m and "employee" in m for m in names)
    assert ".pdf]" not in names[-1]
    assert "Vikram Singh" in sidebar_text(chat)
    assert not any("IT Admin Dashboard" in h.value for h in chat.header)
    source_labels = [e.label for e in chat.expander if e.label.startswith("📚 Sources (")]
    assert source_labels
    assert all(int(label.split("(", 1)[1].split(")", 1)[0]) <= 2 for label in source_labels)


def test_no_sources_are_shown_when_answer_says_kb_has_no_article(chat, monkeypatch):
    chat.fake.final_text = (
        "The IT knowledge base does not have a specific article addressing general Bluetooth issues. "
        "Would you like me to prepare a support ticket?"
    )

    class Retriever:
        def search(self, _query):
            return [{
                "ref_id": "KB-LAP-001",
                "title": "Laptop troubleshooting",
                "source": "KB_Laptop_Troubleshooting.pdf",
                "page": 1,
                "score": 0.6,
                "text": "Laptop troubleshooting information.",
            }]

    monkeypatch.setattr(ks, "get_retriever", lambda: Retriever())
    say(chat, "I am having a Bluetooth issue")
    say(chat, "EMP005")

    assert "does not have a specific article" in transcript(chat)[-1][1]
    assert not any(e.label.startswith("📚 Sources (") for e in chat.expander)


def test_clear_conversation_deletes_its_checkpoint(chat):
    say(chat, "EMP005 My VPN is disconnected")
    thread_id = chat.session_state["thread_id"]
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    assert checkpointer.get_tuple(config) is not None

    next(button for button in chat.button if button.label == "Clear / New conversation").click().run()

    assert chat.session_state["thread_id"] != thread_id
    assert checkpointer.get_tuple(config) is None


def test_wrong_id_is_rejected_and_locks_after_max_attempts(chat):
    say(chat, "my vpn is down")
    say(chat, "EMP999")
    assert "couldn't match" in transcript(chat)[-1][1] and chat.session_state["user_id"] is None
    say(chat, "XYZ1")
    say(chat, "ABC2")
    assert "attempt limit" in transcript(chat)[-1][1]
    say(chat, "EMP005")                                          # locked: even a valid ID is refused for now
    assert chat.session_state["user_id"] is None and "Too many" in transcript(chat)[-1][1]


def test_non_id_reply_does_not_count_as_attempt(chat):
    say(chat, "my vpn is down")
    say(chat, "why do you need that, my vpn is still down right now")
    assert chat.session_state["id_attempts"] == 0
    assert "still need your Employee ID" in transcript(chat)[-1][1]


def test_it_admin_is_detected_from_the_database_and_sees_dashboard(chat):
    say(chat, "How do I add a shared mailbox to Outlook?")
    say(chat, "EMP030")
    assert chat.session_state["user_id"] == "EMP030"
    assert any("IT Admin Dashboard" in h.value for h in chat.header)
    assert "IT Admin" in sidebar_text(chat)


def test_id_can_be_given_in_the_first_message(chat):
    say(chat, "EMP002 my password has expired")
    assert chat.session_state["user_id"] == "EMP002"
    assert chat.fake.calls[0] == "knowledge_search"                       # the question reached the agent
    assert "How can I help" not in transcript(chat)[-1][1]


def test_id_only_first_message_signs_in_and_asks_how_to_help(chat):
    say(chat, "EMP003")
    assert chat.session_state["user_id"] == "EMP003" and "How can I help" in transcript(chat)[-1][1]


def test_out_of_domain_question_after_sign_in(chat):
    chat.fake.category = "out_of_scope"
    say(chat, "EMP005")
    say(chat, "Who won the cricket world cup?")
    assert transcript(chat)[-1][1] == OUT_OF_SCOPE_MESSAGE


def test_secret_in_message_is_not_stored_or_sent(chat):
    say(chat, "EMP005")
    say(chat, "my password is Summer2024!")
    shown = " ".join(m for _r, m in transcript(chat))
    assert "Summer2024" not in shown and "don't share passwords" in shown
    assert chat.fake.calls == []


def test_sign_out_returns_to_anonymous_state(chat):
    say(chat, "EMP030")
    next(b for b in chat.sidebar.button if "Sign out" in b.label).click().run()
    assert chat.session_state["user_id"] is None and not any("IT Admin Dashboard" in h.value for h in chat.header)

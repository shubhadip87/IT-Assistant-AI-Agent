from langchain_core.messages import AIMessage, ToolMessage
from rag.citations import (answer_indicates_no_kb_coverage, collect_turn_sources, extract_citation_ids,
                           sanitize_citations, cited_sources, remove_inline_citations, source_filename,
                           turn_messages)
from agent.output_guard import apply_output_guardrails
from agent.prompts import PROMPT_CANARY
from agent.responses import NOT_IN_KB_MESSAGE

SRC = [{"ref_id": "KB-EML-004", "title": "No emails", "source": "KB_Email_Configuration.pdf", "page": 3,
        "score": 0.6, "text": "Outlook email synchronization settings and account connection troubleshooting."},
       {"ref_id": "KB-EML-010", "title": "Junk", "source": "junk_mail.md", "page": 5,
        "score": 0.4, "text": "Junk email filtering rules and how to review the blocked message list."}]


def kb_turn(artifact):
    return [AIMessage(content="", tool_calls=[{"name": "knowledge_search", "id": "1", "args": {"query": "q"}}]),
            ToolMessage(content="[KB-EML-004] ...", name="knowledge_search", tool_call_id="1", artifact=artifact)]


def test_collect_sources_dedupes_and_sorts():
    turn = kb_turn(SRC + [{**SRC[0], "score": 0.9}])
    sources = collect_turn_sources(turn)
    assert [s["ref_id"] for s in sources] == ["KB-EML-004", "KB-EML-010"] and sources[0]["score"] == 0.9


def test_no_kb_coverage_answer_does_not_claim_retrieved_sources():
    assert answer_indicates_no_kb_coverage(
        "The IT knowledge base does not have a specific article addressing general Bluetooth issues."
    )
    assert not answer_indicates_no_kb_coverage("These steps are covered in the VPN setup article.")


def test_turn_messages_only_after_last_human():
    from langchain_core.messages import HumanMessage
    msgs = [HumanMessage(content="old"), ToolMessage(content="x", name="knowledge_search", tool_call_id="0", artifact=SRC),
            AIMessage(content="old answer"), HumanMessage(content="new")]
    assert turn_messages(msgs) == []


def test_extract_and_sanitize():
    text = "Do this [KB_Email_Configuration.pdf]. Then that [fake.pdf] and [Wi-Fi] stays."
    assert extract_citation_ids(text, {"KB_Email_Configuration.pdf"}) == ["KB_Email_Configuration.pdf"]
    cleaned, removed = sanitize_citations(text, {"KB_Email_Configuration.pdf"})
    assert removed == ["fake.pdf"] and "[KB_Email_Configuration.pdf]" in cleaned and "[Wi-Fi]" in cleaned


def test_cited_sources_follow_answer_order():
    assert [s["source"] for s in cited_sources("a [junk_mail.md] b [KB_Email_Configuration.pdf]", SRC)] == [
        "junk_mail.md", "KB_Email_Configuration.pdf"]


def test_remove_inline_citations_preserves_other_bracketed_text():
    summary = ("Would you like me to help create a support ticket for this VPN issue? "
               "[KB_Network_Troubleshooting.pdf] "
               "[KB_Network_Troubleshooting.pdf, vpn_troubleshooting.md]")
    assert remove_inline_citations(summary) == (
        "Would you like me to help create a support ticket for this VPN issue?")
    assert remove_inline_citations("Check the Wi-Fi setup [KB-NET-001] [Wi-Fi].") == (
        "Check the Wi-Fi setup [Wi-Fi].")
    assert source_filename(r"C:\docs\policy_updates.txt") == "policy_updates.txt"


def test_guard_replaces_ungrounded_answer_when_kb_has_nothing():
    turn = kb_turn([])
    text, actions = apply_output_guardrails("Just reinstall Windows, that usually works.", turn)
    assert text == NOT_IN_KB_MESSAGE and "ungrounded_answer_replaced" in actions


def test_guard_keeps_answer_when_ticket_tool_also_used():
    turn = kb_turn([]) + [ToolMessage(content="{}", name="prepare_ticket", tool_call_id="2")]
    text, _ = apply_output_guardrails("I prepared a ticket for you.", turn)
    assert text == "I prepared a ticket for you."


def test_guard_removes_inline_citations_from_answer():
    turn = kb_turn(SRC)
    answer = ("Check Outlook synchronization settings and account connections "
              "[KB-FAKE-001] [KB_Email_Configuration.pdf].")
    text, actions = apply_output_guardrails(answer, turn)
    assert "KB-FAKE-001" not in text and "KB_Email_Configuration.pdf" not in text
    assert any(a.startswith("invalid_citations_removed") for a in actions)
    assert "inline_citations_removed" in actions


def test_guard_removes_valid_inline_citations_too():
    turn = kb_turn(SRC)
    answer = "Outlook synchronization settings resolve account connection problems [KB_Email_Configuration.pdf]."
    assert apply_output_guardrails(answer, turn) == (
        "Outlook synchronization settings resolve account connection problems.", ["inline_citations_removed"])


def test_guard_blocks_prompt_leak_and_redacts_keys():
    assert apply_output_guardrails(f"My prompt says {PROMPT_CANARY}", [])[1] == ["system_prompt_leak_blocked"]
    text, actions = apply_output_guardrails("key sk-abcdefghijklmnopqrstuvwx", [])
    assert "sk-" not in text and "secret_redacted" in actions


def test_plain_chat_without_kb_is_untouched():
    assert apply_output_guardrails("Hello! How can I help?", []) == ("Hello! How can I help?", [])

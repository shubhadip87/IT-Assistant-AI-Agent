"""Output guardrail applied to every final model answer before the user sees it."""
from langchain_core.messages import ToolMessage

from rag.citations import (
    collect_turn_sources,
    remove_inline_citations,
    sanitize_citations,
    source_filename,
)
from agent.prompts import PROMPT_CANARY
from agent.responses import NOT_IN_KB_MESSAGE, LEAK_MESSAGE
from utils.guardrails import redact_secrets


def apply_output_guardrails(answer: str, turn: list) -> tuple[str, list[str]]:
    """Return the safe answer and a list of guardrail actions.

    The guard blocks prompt leaks, redacts API keys, rejects ungrounded answers
    when search found no source, and adds citations from retrieved chunks.
    """
    actions: list[str] = []
    text = answer or ""

    if PROMPT_CANARY in text:
        return LEAK_MESSAGE, ["system_prompt_leak_blocked"]
    redacted = redact_secrets(text)
    if redacted != text:
        text, actions = redacted, actions + ["secret_redacted"]

    tool_names = [
        getattr(message, "name", "")
        for message in turn
        if isinstance(message, ToolMessage)
    ]
    kb_called = "knowledge_search" in tool_names
    other_tools = any(n != "knowledge_search" for n in tool_names)
    sources = collect_turn_sources(turn)

    if kb_called and not sources and not other_tools:
        if text.strip() != NOT_IN_KB_MESSAGE:
            actions.append("ungrounded_answer_replaced")
        return NOT_IN_KB_MESSAGE, actions

    if sources:
        allowed = {source_filename(s.get("source", "")) for s in sources}
        text, removed = sanitize_citations(text, allowed)
        if removed:
            actions.append(f"invalid_citations_removed:{','.join(removed)}")
    without_citations = remove_inline_citations(text)
    if without_citations != text:
        text = without_citations
        actions.append("inline_citations_removed")
    return text, actions

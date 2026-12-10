"""Typed state fields shared by the LangGraph nodes."""

from typing import Any, Optional
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages

class SupportState(TypedDict, total=False):
    """Values that may be read or written during an assistant turn."""
    messages: Annotated[list[Any], add_messages]
    user_id: str
    employee_id: Optional[str]
    memory_context: str
    pending_ticket: Optional[dict]
    awaiting_confirmation: bool
    last_tool: Optional[str]
    error: Optional[str]
    intent: Optional[str]          # it_support | ticket | smalltalk | out_of_scope | unknown
    _route: Optional[str]
    _memory_message: Optional[str]
    _conversation_message: Optional[str]
    _blocked_message: Optional[str]
    conversation_summary: str
    summarized_turn_count: int

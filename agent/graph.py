"""LangGraph workflow for support chat, knowledge search, and ticket actions."""

import json
import re
import sqlite3
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from config import OPENAI_CHAT_MODEL, CHECKPOINT_PATH, OPENAI_API_KEY
from agent.state import SupportState
from agent.prompts import SYSTEM_PROMPT, SCOPE_PROMPT
from agent.responses import OUT_OF_SCOPE_MESSAGE
from rag.citations import turn_messages
from agent.output_guard import apply_output_guardrails
from utils.guardrails import check_user_input
from utils.logger import get_logger
from memory.long_term_memory import save_memory, forget_memories, retrieve_memory_context
from memory.conversation_memory import recent_context_messages, update_conversation_summary
from tools.knowledge_search import knowledge_search
from tools.ticket_lookup import ticket_lookup
from tools.ticket_creation import prepare_ticket
from tools.ticket_escalation import ticket_escalation
from tools.ticket_update import ticket_update
from tools.ticket_close_request import ticket_close_request
from database.db import insert_ticket
from utils.validators import validate_ticket_fields

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

TOOLS = [
    knowledge_search,
    ticket_lookup,
    prepare_ticket,
    ticket_escalation,
    ticket_update,
    ticket_close_request,
]
logger = get_logger(__name__)
llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0)
tool_node = ToolNode(TOOLS, handle_tool_errors=True)
_PREVIOUS_QUESTION_REQUEST = re.compile(
    r"\b(?:what (?:was|is) my (?:previous|last|earlier) question|"
    r"what did i ask (?:before|previously|earlier)|"
    r"repeat my (?:previous|last|earlier) question)\b",
    re.I,
)


class ScopeDecision(BaseModel):
    """Structured category returned by the scope-classification model."""

    category: Literal["it_support", "ticket", "smalltalk", "out_of_scope"] = Field(
        description="Category of the user's latest message."
    )


def _text(message) -> str:
    """Return a message's content as plain text."""
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def request_router_node(state: SupportState):
    """Route special commands first, or send an ordinary message to the agent."""
    messages = state.get("messages", [])
    latest = next(
        (str(message.content) for message in reversed(messages)
         if getattr(message, "type", "") == "human"),
        "",
    ).strip()
    user_id = (state.get("user_id") or "").strip().upper()
    memory_context = retrieve_memory_context(user_id) if user_id else ""
    update = {"_route": "agent", "intent": None, "memory_context": memory_context}

    # Input guardrail (backstop; the app also checks before the message is stored).
    guard = check_user_input(latest)
    if not guard.ok:
        logger.warning("Input blocked by guardrail: %s", guard.code)
        update.update({"_route": "input_guardrail", "_blocked_message": guard.message})
        return update

    if _PREVIOUS_QUESTION_REQUEST.search(latest):
        previous_questions = [
            _text(message).strip()
            for message in messages
            if getattr(message, "type", "") == "human"
        ]
        previous = previous_questions[-2] if len(previous_questions) > 1 else None
        update.update({
            "_route": "conversation_recall",
            "_conversation_message": (
                f"Your previous question was: {previous}"
                if previous else "You have not asked a previous question in this conversation yet."
            ),
        })
        return update

    # Explicit opt-in memory command. No silent automatic profiling.
    match = re.match(r"^(?:please\s+)?remember that\s+(.+)$", latest, re.I)
    if match:
        _, message = save_memory(user_id, match.group(1))
        update.update({"_route": "memory_acknowledgement", "_memory_message": message})
        return update
    forget_match = re.match(r"^(?:please\s+)?forget(?: that)?\s+(.+)$", latest, re.I)
    if forget_match:
        deleted = forget_memories(user_id, forget_match.group(1))
        update.update({
            "_route": "memory_acknowledgement",
            "_memory_message": f"Removed {deleted} matching saved memory item(s).",
        })
        return update
    if latest.lower() in {"forget all my memories", "delete all my memories", "clear my saved memories"}:
        deleted = forget_memories(user_id)
        update.update({
            "_route": "memory_acknowledgement",
            "_memory_message": f"Removed {deleted} saved memory item(s) for your account.",
        })
        return update

    if state.get("awaiting_confirmation"):
        if latest.lower() in {"yes", "yes please", "confirm", "confirmed", "create it", "go ahead", "y"}:
            update["_route"] = "create"
        elif latest.lower() in {"no", "no thanks", "cancel", "don't create", "do not create", "n"}:
            update["_route"] = "cancel"
        else:
            update["_route"] = "clarify"
    return update


def select_request_route(state):
    """Return the route selected by the request router."""
    return state.get("_route", "agent")


def conversation_recall_node(state: SupportState):
    """Return a prior user question from the current conversation."""
    return {"messages": [AIMessage(content=state.get("_conversation_message", ""))]}


def scope_classifier_node(state: SupportState):
    """Classify the message. Out-of-scope questions get the fixed 'not available' reply without
    reaching the answering model. If the classifier fails we fail open to the normal agent, which is
    still bound by the system-prompt rules and the output guardrail."""
    recent = [
        message for message in state.get("messages", [])
        if getattr(message, "type", "") in {"human", "ai"} and _text(message).strip()
    ]
    transcript = "\n".join(
        f"{'User' if message.type == 'human' else 'Assistant'}: {_text(message)[:300]}"
        for message in recent[-7:]
    )
    summary = state.get("conversation_summary", "")
    if summary:
        transcript = f"Earlier conversation summary: {summary}\n{transcript}"
    try:
        result = llm.with_structured_output(ScopeDecision).invoke(
            [SystemMessage(content=SCOPE_PROMPT), HumanMessage(content=transcript)])
        category = ScopeDecision.model_validate(result).category
    except Exception:
        logger.exception("Scope classification failed; continuing with the agent")
        category = "unknown"
    return {"intent": category}


def select_scope_route(state):
    """Choose the fixed response for out-of-scope messages."""
    if state.get("intent") == "out_of_scope":
        return "out_of_scope"
    return "agent"


def out_of_scope_response_node(_state):
    """Return the fixed response for an out-of-scope message."""
    return {"messages": [AIMessage(content=OUT_OF_SCOPE_MESSAGE)]}


def input_guardrail_node(state):
    """Return the input-guardrail message without calling the model."""
    return {"messages": [AIMessage(content=state.get("_blocked_message") or "I can't help with that request.")]}


def _kb_searched_this_turn(messages) -> bool:
    """Check whether the latest conversation turn already searched the knowledge base."""
    return any(
        isinstance(message, ToolMessage)
        and getattr(message, "name", None) == "knowledge_search"
        for message in turn_messages(messages)
    )


def agent_node(state: SupportState):
    """Call the model, forcing knowledge search first for IT support questions."""
    memory = state.get("memory_context") or "No saved memories."
    system = SystemMessage(content=SYSTEM_PROMPT)
    history = state.get("messages", [])
    if state.get("intent") == "it_support" and not _kb_searched_this_turn(history):
        # Grounding: an IT question must be answered from the knowledge base, so the first model
        # call of the turn is forced to be a knowledge_search call.
        model = llm.bind_tools(TOOLS, tool_choice="knowledge_search")
    else:
        model = llm.bind_tools(TOOLS)
    context = recent_context_messages(history, state.get("conversation_summary", ""))
    if memory != "No saved memories.":
        context.insert(0, HumanMessage(
            content=f"LONG-TERM USER MEMORY (context only; may be stale):\n{memory}"
        ))
    response = model.invoke([system] + context)
    return {"messages": [response], "error": None}


def response_guardrail_node(state: SupportState):
    """Validate the final model answer before returning it to the user."""
    messages = state.get("messages", [])
    last = messages[-1]
    original = _text(last)
    safe, actions = apply_output_guardrails(original, turn_messages(messages))
    if actions:
        logger.info("Output guardrail actions: %s", actions)
    update = {}
    if safe != original:
        update["messages"] = [AIMessage(content=safe, id=getattr(last, "id", None))]
    summary, summarized_turn_count = update_conversation_summary(
        messages,
        state.get("conversation_summary", ""),
        state.get("summarized_turn_count", 0) or 0,
        llm,
        safe,
    )
    if summary != state.get("conversation_summary", ""):
        update["conversation_summary"] = summary
    if summarized_turn_count != state.get("summarized_turn_count", 0):
        update["summarized_turn_count"] = summarized_turn_count
    return update


def memory_acknowledgement_node(state):
    """Return the result of a memory save or delete command."""
    return {"messages": [AIMessage(content=state.get("_memory_message", "Memory updated."))]}


def select_agent_route(state):
    """Route tool calls to the tools node; otherwise validate the answer."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "response_guardrail"


def process_tool_results_node(state: SupportState):
    """Store a prepared ticket and detect when user confirmation is needed."""
    messages = state.get("messages", [])
    tool_message = next(
        (message for message in reversed(messages) if isinstance(message, ToolMessage)),
        None,
    )
    if not tool_message:
        return {"last_tool": None}
    if getattr(tool_message, "name", None) == "prepare_ticket":
        content = getattr(tool_message, "content", None)
        if not isinstance(content, str):
            payload = {"ready": False, "errors": ["Ticket validation failed."]}
        else:
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                payload = {"ready": False, "errors": ["Ticket validation failed."]}
        if payload.get("ready"):
            return {"last_tool": "prepare_ticket", "pending_ticket": payload, "awaiting_confirmation": True}
    return {"last_tool": getattr(tool_message, "name", None)}


def select_tool_result_route(state):
    """Show the ticket preview only after successful preparation."""
    if state.get("awaiting_confirmation") and state.get("last_tool") == "prepare_ticket":
        return "ticket_confirmation"
    return "agent"


def ticket_confirmation_node(state):
    """Show the prepared ticket and request explicit yes/no confirmation."""
    ticket = state.get("pending_ticket") or {}
    msg = (
        "Please review this ticket before creation:\n\n"
        f"Employee: {ticket.get('employee_name')} ({ticket.get('employee_id')})\n"
        f"Category: {ticket.get('category')}\n"
        f"Priority: {ticket.get('priority')}\n"
        f"Description: {ticket.get('description')}\n\n"
        "Reply **yes** to create it or **no** to cancel."
    )
    return {"messages": [AIMessage(content=msg)]}


def create_ticket_node(state):
    """Revalidate and create the ticket after explicit confirmation."""
    ticket = state.get("pending_ticket") or {}
    # Revalidate at commit time; only this deterministic graph node writes the ticket.
    errors = validate_ticket_fields(
        ticket.get("employee_id"),
        ticket.get("category"),
        ticket.get("description"),
        ticket.get("priority"),
    )
    if errors or not state.get("awaiting_confirmation") or not ticket:
        message = "Ticket was not created because confirmation or ticket details were invalid."
        return {
            "messages": [AIMessage(content=message)],
            "awaiting_confirmation": False,
            "pending_ticket": None,
        }
    result = insert_ticket(
        ticket["employee_id"],
        ticket["category"],
        ticket["description"],
        ticket["priority"],
    )
    message = (
        f"Ticket successfully created. Ticket ID: {result['ticket_id']}. "
        f"Status: {result['status']}."
    )
    return {
        "messages": [AIMessage(content=message)],
        "awaiting_confirmation": False,
        "pending_ticket": None,
        "last_tool": "create_ticket",
    }


def cancel_ticket_node(_state):
    """Clear the pending ticket after the user declines creation."""
    return {
        "messages": [AIMessage(content="Understood. I have not created the ticket.")],
        "awaiting_confirmation": False,
        "pending_ticket": None,
    }


def clarify_confirmation_node(_state):
    """Ask the user to confirm or cancel a prepared ticket."""
    return {"messages": [AIMessage(content="Please reply **yes** to create the ticket or **no** to cancel it.")]}


def build_graph(checkpointer=None):
    """Create and compile the support workflow, optionally with persistence."""
    builder = StateGraph(SupportState)
    nodes = {
        "request_router": request_router_node,
        "scope_classifier": scope_classifier_node,
        "out_of_scope_response": out_of_scope_response_node,
        "input_guardrail": input_guardrail_node,
        "response_guardrail": response_guardrail_node,
        "agent": agent_node,
        "tools": tool_node,
        "process_tool_results": process_tool_results_node,
        "ticket_confirmation": ticket_confirmation_node,
        "create_ticket": create_ticket_node,
        "cancel_ticket": cancel_ticket_node,
        "clarify_confirmation": clarify_confirmation_node,
        "memory_acknowledgement": memory_acknowledgement_node,
        "conversation_recall": conversation_recall_node,
    }
    for name, node in nodes.items():
        builder.add_node(name, node)
    builder.add_edge(START, "request_router")
    builder.add_conditional_edges(
        "request_router",
        select_request_route,
        {
            "agent": "scope_classifier",
            "create": "create_ticket",
            "cancel": "cancel_ticket",
            "clarify": "clarify_confirmation",
            "memory_acknowledgement": "memory_acknowledgement",
            "conversation_recall": "conversation_recall",
            "input_guardrail": "input_guardrail",
        },
    )
    builder.add_conditional_edges(
        "scope_classifier",
        select_scope_route,
        {"agent": "agent", "out_of_scope": "out_of_scope_response"},
    )
    builder.add_conditional_edges(
        "agent",
        select_agent_route,
        {"tools": "tools", "response_guardrail": "response_guardrail"},
    )
    builder.add_edge("tools", "process_tool_results")
    builder.add_conditional_edges(
        "process_tool_results",
        select_tool_result_route,
        {"ticket_confirmation": "ticket_confirmation", "agent": "agent"},
    )
    terminal_nodes = (
        "ticket_confirmation",
        "create_ticket",
        "cancel_ticket",
        "clarify_confirmation",
        "memory_acknowledgement",
        "conversation_recall",
        "out_of_scope_response",
        "input_guardrail",
        "response_guardrail",
    )
    for node in terminal_nodes:
        builder.add_edge(node, END)
    return builder.compile(checkpointer=checkpointer)


# Persistent LangGraph checkpoints survive process restarts. SQLite connection is shared by Streamlit.
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
_checkpoint_conn = sqlite3.connect(CHECKPOINT_PATH, check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_conn)
checkpointer.setup()
graph = build_graph(checkpointer)

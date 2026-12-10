"""Streamlit interface for employee sign-in, support chat, and ticket administration."""

import time
import uuid

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from rag.citations import (
    turn_messages,
    collect_turn_sources,
    format_source,
    answer_indicates_no_kb_coverage,
)
from agent.graph import graph, checkpointer
from config import OPENAI_CHAT_MODEL, MAX_ID_ATTEMPTS, ID_LOCKOUT_SECONDS
from database.db import (
    init_db, get_employee, list_all_tickets,
    update_ticket_status, get_ticket_status_history, ADMIN_STATUSES,
)
from memory.long_term_memory import list_memories, forget_memories
from utils.guardrails import check_user_input
from utils.identity import find_employee_in_text, looks_like_id_attempt, remove_employee_id, has_question
from utils.logger import get_logger

logger = get_logger(__name__)
MAX_DISPLAY_SOURCES = 2
st.set_page_config(page_title="Agentic IT Support Assistant", page_icon="🎫", layout="wide")
init_db()

# --------------------------------------------------------------------------- session state
_DEFAULTS = {
    "thread_id": lambda: str(uuid.uuid4()),
    "chat_history": list,
    "tool_events": list,
    "user_id": lambda: None,            # set only after the Employee ID is matched in the database
    "pending_question": lambda: None,   # question asked before the Employee ID was known
    "awaiting_id": lambda: False,
    "id_attempts": lambda: 0,
    "locked_until": lambda: 0.0,
}
for _key, _factory in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _factory()

employee = get_employee(st.session_state.user_id) if st.session_state.user_id else None
if st.session_state.user_id and not employee:       # record removed/deactivated since sign-in
    st.session_state.user_id = None


def reset_conversation():
    """Start a new chat thread and clear in-page conversation data."""
    checkpointer.delete_thread(st.session_state.thread_id)
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    st.session_state.tool_events = []


def sign_out():
    """Sign out the current employee and reset identity-related session state."""
    reset_conversation()
    st.session_state.user_id = None
    st.session_state.pending_question = None
    st.session_state.awaiting_id = False
    st.session_state.id_attempts = 0


def add_message(role, content, sources=None):
    """Append one message and its verified sources to the chat history."""
    st.session_state.chat_history.append({"role": role, "content": content, "sources": sources or []})


# --------------------------------------------------------------------------- chat logic
def run_agent(question: str):
    """Send one question to the LangGraph agent and store the answer with its verified sources."""
    try:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Searching the knowledge base..."):
            result = graph.invoke(
                {"messages": [HumanMessage(content=question)], "user_id": st.session_state.user_id},
                config=config,
            )
        messages = result.get("messages", [])
        turn = turn_messages(messages)
        for message in turn:
            if getattr(message, "type", "") == "tool":
                event = f"Tool: {getattr(message, 'name', 'unknown')} | {str(message.content)[:350]}"
                st.session_state.tool_events.append(event)
        answer = next((m.content for m in reversed(turn) if isinstance(m, AIMessage) and m.content),
                      "I couldn't generate a response. Please try again.")
        sources = (
            []
            if answer_indicates_no_kb_coverage(answer)
            else collect_turn_sources(turn)[:MAX_DISPLAY_SOURCES]
        )
        add_message("assistant", answer, sources)
    except Exception:
        logger.exception("Chat request failed")
        add_message("assistant", "The request failed. Check your OpenAI API key, API access and application logs, then try again.")


def sign_in(emp: dict):
    """Store the verified employee identity and begin a user-specific chat thread."""
    st.session_state.user_id = emp["employee_id"]
    st.session_state.thread_id = str(uuid.uuid4())   # a fresh, user-specific conversation thread
    st.session_state.awaiting_id = False
    st.session_state.id_attempts = 0
    if emp["role"] == "it_admin":
        role = "an **IT Admin**. The IT Admin Dashboard is now available above the chat"
    else:
        role = "an **employee**"
    first_name = emp["full_name"].split()[0]
    add_message(
        "assistant",
        f"Thanks, {first_name}. Your Employee ID **{emp['employee_id']}** is verified "
        f"and you are signed in as {role}.",
    )


def handle_identity(prompt: str):
    """No one is signed in yet. The first question is held back, the Employee ID is requested and
    matched against the employee database, then the held question is answered."""
    if time.time() < st.session_state.locked_until:
        minutes = int((st.session_state.locked_until - time.time()) // 60) + 1
        add_message(
            "assistant",
            f"Too many unsuccessful Employee ID attempts. Please try again in about "
            f"{minutes} minute(s) or contact the Service Desk.",
        )
        return
    emp = find_employee_in_text(prompt)
    if emp:
        question = st.session_state.pending_question or remove_employee_id(prompt, emp["employee_id"])
        st.session_state.pending_question = None
        sign_in(emp)
        if has_question(question):
            run_agent(question)
        else:
            add_message("assistant", "How can I help you today?")
        return
    if st.session_state.awaiting_id:
        if looks_like_id_attempt(prompt):
            st.session_state.id_attempts += 1
            if st.session_state.id_attempts >= MAX_ID_ATTEMPTS:
                st.session_state.locked_until = time.time() + ID_LOCKOUT_SECONDS
                st.session_state.pending_question = None
                st.session_state.awaiting_id = False
                st.session_state.id_attempts = 0
                add_message(
                    "assistant",
                    "That Employee ID could not be matched and the attempt limit has been reached. "
                    "Please contact the Service Desk if you need help.",
                )
            else:
                left = MAX_ID_ATTEMPTS - st.session_state.id_attempts
                add_message(
                    "assistant",
                    f"I couldn't match that Employee ID in the employee database. "
                    f"Please check it and try again ({left} attempt(s) left).",
                )
        else:
            add_message(
                "assistant",
                "I still need your Employee ID before I can answer your question. "
                "Please type it (for example, EMP005).",
            )
        return
    st.session_state.pending_question = prompt       # first question: ask for the ID
    st.session_state.awaiting_id = True
    add_message(
        "assistant",
        "Before I can help, I need to verify who you are. Please enter your **Employee ID** "
        "(for example, EMP005), and I'll answer your question right after.",
    )


def handle_prompt(prompt: str):
    """Validate a chat message before routing it to sign-in or the agent."""
    guard = check_user_input(prompt)
    if not guard.ok:
        # Blocked text (injection attempts, pasted secrets) is not stored, shown again, or sent to the model.
        add_message("user", "_(message not sent)_")
        add_message("assistant", guard.message)
        return
    add_message("user", prompt)
    with st.chat_message("user"):       # show it right away while the agent works
        st.markdown(prompt)
    if st.session_state.user_id:
        run_agent(prompt)
    else:
        handle_identity(prompt)


# --------------------------------------------------------------------------- UI
st.title("🎫 Agentic AI – IT Support Assistant")
st.caption(f"LangGraph · OpenAI ({OPENAI_CHAT_MODEL}) · SQLite · FAISS + BM25 · Cited answers · Guardrails · Long-term user memory")

with st.sidebar:
    st.subheader("Signed-in user")
    if employee:
        st.caption(f"**{employee['full_name']}** ({employee['employee_id']})")
        st.caption(f"Department: **{employee['department']}**")
        st.caption(f"Role: **{'IT Admin' if employee['role'] == 'it_admin' else 'Employee'}**")
        if st.button("Sign out / switch user", use_container_width=True):
            sign_out()
            st.rerun()
    else:
        st.caption("Not signed in. Ask your question and you will be asked for your Employee ID.")
    st.info("Identity is checked only by matching the Employee ID in the employee database. This is a demo, not a secure login.")
    st.divider()
    st.subheader("Session")
    st.caption("Conversation / thread ID")
    st.code(st.session_state.thread_id[:12])
    if st.button("Clear / New conversation", use_container_width=True):
        reset_conversation()
        st.rerun()
    if employee:
        st.divider()
        st.subheader("Long-term memory")
        st.caption("Save a fact by writing: Remember that ...")
        memories = list_memories(st.session_state.user_id)
        if memories:
            for memory in memories:
                st.write("• " + memory["memory_text"])
            if st.button("Forget all saved memories", use_container_width=True):
                forget_memories(st.session_state.user_id)
                st.rerun()
        else:
            st.caption("No saved memories for this user.")
    st.divider()
    st.subheader("Available tools")
    st.markdown("- 📚 Knowledge Search (cited)\n- 🔎 Ticket Lookup\n- 🎫 Ticket Creation\n- 🚨 Ticket Escalation (user-requested, after 4 hours)\n- 📝 Ticket Update (IT Admin only)\n- 🔒 Ticket Closure Request (employee)")

# IT Admin dashboard: shown only when the verified Employee ID belongs to an IT admin.
if employee and employee["role"] == "it_admin":
    st.header("🛠️ IT Admin Dashboard")
    st.caption("Review all employee tickets and update their status. Each change is recorded in the ticket audit history.")
    tickets = list_all_tickets()
    if tickets:
        st.metric("Total tickets", len(tickets))
        st.dataframe(tickets, use_container_width=True, hide_index=True)
        st.subheader("Update ticket status")
        ticket_ids = [ticket["ticket_id"] for ticket in tickets]
        ticket_map = {ticket["ticket_id"]: ticket for ticket in tickets}
        selected_ticket_id = st.selectbox(
            "Select ticket",
            ticket_ids,
            format_func=lambda ticket_id: f"{ticket_id} — {ticket_map[ticket_id]['employee_name'] or ticket_map[ticket_id]['employee_id']} — {ticket_map[ticket_id]['status']}",
        )
        selected_ticket = ticket_map[selected_ticket_id]
        with st.form("admin_ticket_update_form"):
            st.write(f"**Current status:** {selected_ticket['status']}")
            allowed_statuses = list(ADMIN_STATUSES)
            if not selected_ticket.get("closure_requested_at"):
                allowed_statuses.remove("Closed")
            current_status = selected_ticket["status"]
            if current_status == "Closure Requested":
                current_status = "Resolved"
            new_status = st.selectbox(
                "New status", allowed_statuses,
                index=allowed_statuses.index(current_status) if current_status in allowed_statuses else 0,
                help="Closed is available only after the employee has requested closure.",
            )
            admin_note = st.text_area("Admin update / resolution note", placeholder="Describe the action taken or resolution...")
            submitted = st.form_submit_button("Update ticket", type="primary")
            if submitted:
                result = update_ticket_status(st.session_state.user_id, selected_ticket_id, new_status, admin_note)
                if result["success"]:
                    st.success(f"{selected_ticket_id} updated: {result['old_status']} → {result['new_status']}")
                    st.rerun()
                else:
                    st.error(result["message"])
        with st.expander(f"Status change history — {selected_ticket_id}"):
            history = get_ticket_status_history(selected_ticket_id)
            if history:
                st.dataframe(history, use_container_width=True, hide_index=True)
            else:
                st.caption("No administrator status changes have been recorded for this ticket yet.")
    else:
        st.info("No tickets have been created yet.")
    st.divider()

st.subheader("AI Support Assistant")
if not st.session_state.chat_history:
    st.info("👋 Ask your IT question to get started. I'll ask for your Employee ID first so I can verify you.")
for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            with st.expander(f"📚 Sources ({len(item['sources'])})"):
                for source in item["sources"]:
                    st.markdown("- " + format_source(source))

with st.expander("Tool / action activity", expanded=False):
    if st.session_state.tool_events:
        for event in st.session_state.tool_events[-20:]:
            st.write(event)
    else:
        st.caption("Tool activity will appear here.")

placeholder = ("Ask about VPN, laptop, email, passwords, or an existing ticket..." if employee
               else "Ask your IT question (I'll ask for your Employee ID first)...")
prompt = st.chat_input(placeholder)
if prompt:
    handle_prompt(prompt)
    st.rerun()   # refresh the sidebar / admin dashboard after sign-in and redraw the conversation

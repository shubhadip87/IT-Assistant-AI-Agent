"""Tool for looking up tickets owned by the signed-in employee."""

from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import USER_VISIBLE_STATUSES, find_tickets, get_employee

def closure_label(ticket: dict) -> str:
    """Closure state derived from the ticket status. closure_requested_at is kept as history after an
    IT Admin closes the ticket, so it must not be used on its own to say a request is still pending."""
    status = ticket.get("status")
    if status == "Closed":
        return "Closed by IT Admin (no further action needed)"
    if status == "Closure Requested":
        return "Pending IT Admin approval"
    return "Not requested"


@tool
def ticket_lookup(
    employee_id: Annotated[str, InjectedState("user_id")],
    keyword: str = "",
    status: str = "",
) -> str:
    """List the signed-in employee's tickets, optionally filtered by status or text.

    Use `status` for states such as Open or Resolved. Use `keyword` only for words
    in the ticket category or description.
    """
    employee_id = (employee_id or "").strip().upper()
    employee = get_employee(employee_id)
    if not employee:
        return "No employee profile found for the current session. Please sign in again."
    keyword = (keyword or "").strip()
    status = (status or "").strip()
    if not status and keyword:
        status = next(
            (value for value in USER_VISIBLE_STATUSES if value.lower() == keyword.lower()),
            "",
        )
        if status:
            keyword = ""
    if status:
        canonical_status = next(
            (value for value in USER_VISIBLE_STATUSES if value.lower() == status.lower()),
            None,
        )
        if canonical_status is None:
            return f"Unsupported ticket status. Choose from: {', '.join(USER_VISIBLE_STATUSES)}."
        status = canonical_status
    tickets = find_tickets(employee_id, keyword, status)
    if not tickets:
        return f"No matching tickets found for your employee ID ({employee_id})."
    lines = [f"Employee: {employee['full_name']} ({employee_id})"]
    for ticket in tickets[:10]:
        lines.append(
            f"{ticket['ticket_id']} | {ticket['category']} | Status: {ticket['status']} | "
            f"Priority: {ticket['priority']} | Created: {ticket['created_at']} | "
            f"Description: {ticket['description']} | "
            f"Last admin update: {ticket.get('updated_at') or 'None'} | "
            f"Resolution/update notes: {ticket.get('resolution_notes') or 'None'} | "
            f"Closure request: {closure_label(ticket)}"
        )
    return "\n".join(lines)

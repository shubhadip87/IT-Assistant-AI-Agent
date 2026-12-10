"""IT Admin tool for changing ticket status and recording an update note."""

import json
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import update_ticket_status


@tool("ticket_update")
def ticket_update(
    it_admin_id: Annotated[str, InjectedState("user_id")],
    ticket_id: str,
    new_status: str,
    note: str = "",
) -> str:
    """IT Admin-only tool to update a ticket's status and add an update/resolution note.
    Allowed statuses are Open, In Progress, Pending, Escalated, Resolved and Closed.
    A ticket can be set to Closed only after its employee has explicitly requested closure.
    The current IT Admin identity is injected by the application; never accept an admin ID from the user.
    """
    result = update_ticket_status(it_admin_id, ticket_id, new_status, note)
    return json.dumps(result)

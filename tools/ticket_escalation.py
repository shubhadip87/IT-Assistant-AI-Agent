"""Tool for requesting escalation of the signed-in employee's ticket."""

import json
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import request_ticket_escalation


@tool
def ticket_escalation(
    employee_id: Annotated[str, InjectedState("user_id")],
    ticket_id: str,
    reason: str = "",
) -> str:
    """Request escalation of one of the current employee's unresolved support tickets.
    Escalation is permitted only after four hours have elapsed since ticket creation.
    The application enforces ownership, elapsed time and duplicate-escalation checks.
    """
    result = request_ticket_escalation(employee_id, ticket_id, reason)
    return json.dumps(result)

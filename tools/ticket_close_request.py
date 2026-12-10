"""Tool for requesting closure of a resolved employee ticket."""

import json
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import request_ticket_closure


@tool("ticket_close_request")
def ticket_close_request(
    employee_id: Annotated[str, InjectedState("user_id")],
    ticket_id: str,
    note: str = "",
) -> str:
    """Allow the current employee to request closure of their own ticket after it has been resolved.
    This does not close the ticket; an IT Admin must approve closure using ticket_update.
    """
    return json.dumps(request_ticket_closure(employee_id, ticket_id, note))

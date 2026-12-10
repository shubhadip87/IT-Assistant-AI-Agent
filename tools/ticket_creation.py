"""Tool for validating and previewing a ticket before explicit confirmation."""

import json
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import get_employee
from utils.validators import validate_ticket_fields

@tool
def prepare_ticket(
    employee_id: Annotated[str, InjectedState("user_id")],
    category: str,
    description: str,
    priority: str = "Medium",
) -> str:
    """Validate and prepare a ticket preview for the signed-in employee. Does not create a ticket."""
    employee_id = (employee_id or "").strip().upper()
    category = (category or "").strip().title()
    description = (description or "").strip()
    priority = (priority or "Medium").strip().title()
    errors = validate_ticket_fields(employee_id, category, description, priority)
    employee = get_employee(employee_id) if not errors else None
    if errors or not employee:
        return json.dumps({"ready": False, "errors": errors or ["Signed-in employee was not found."]})
    return json.dumps({"ready": True, "employee_id": employee_id, "employee_name": employee["full_name"],
                       "category": category, "description": description, "priority": priority})

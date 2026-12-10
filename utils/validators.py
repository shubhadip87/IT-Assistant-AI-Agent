"""Validation helpers for ticket fields."""

VALID_PRIORITIES = {"Low", "Medium", "High", "Critical"}


def validate_ticket_fields(employee_id, category, description, priority):
    """Return validation errors for a proposed ticket, or an empty list if valid."""
    errors = []
    if not (employee_id or "").strip():
        errors.append("Employee ID is required.")
    if not (category or "").strip():
        errors.append("Issue category is required.")
    if len((description or "").strip()) < 8:
        errors.append("Please provide a more detailed description (at least 8 characters).")
    if (priority or "").title() not in VALID_PRIORITIES:
        errors.append("Priority must be Low, Medium, High, or Critical.")
    return errors

"""Recognize and remove employee IDs supplied during the sign-in flow."""
import re

from database.db import get_employee

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,19}")
_FILLER = re.compile(
    r"\b(?:my\s+)?employee\s*(?:id|number|no)\b\.?\s*(?:is\b|:|-)?"   # "my employee ID is"
    r"|\bmy\s+id\b\s*(?:is\b|:|-)?"                                  # "my id is"
    r"|\bid\s*(?:is\b|:)", re.I)                                      # "id:" / "id is"


def find_employee_in_text(text: str, max_tokens: int = 12):
    """Return the active employee record whose ID appears in `text`, or None.
    Only IDs that exist in the employee database match; the lookup is parameterised."""
    seen: set[str] = set()
    for token in _TOKEN.findall(text or ""):
        key = token.upper()
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > max_tokens:
            break
        employee = get_employee(key)
        if employee:
            return employee
    return None


def looks_like_id_attempt(text: str) -> bool:
    """A short reply (a few words) is treated as an attempt to type an Employee ID."""
    text = (text or "").strip()
    return 0 < len(text) <= 40 and len(text.split()) <= 4


def remove_employee_id(text: str, employee_id: str) -> str:
    """Remove the ID (and phrases like 'my employee ID is') so the rest can be used as the question."""
    cleaned = re.sub(re.escape(employee_id), " ", text or "", flags=re.I)
    cleaned = _FILLER.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")


def has_question(text: str) -> bool:
    """Return whether text contains at least four alphabetic characters."""
    return len(re.sub(r"[^A-Za-z]", "", text or "")) >= 4

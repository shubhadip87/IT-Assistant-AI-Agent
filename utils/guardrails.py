"""Input and output guardrails (deterministic, no LLM call).

Input  : empty / too long, prompt-injection attempts, secrets pasted into the chat.
Output : see agent/output_guard.py (grounding, citation checks, secret and prompt-leak redaction).
"""
import re
from typing import NamedTuple

from config import MAX_INPUT_LENGTH
from agent.responses import INJECTION_MESSAGE, SECRET_MESSAGE


class GuardResult(NamedTuple):
    """Outcome of checking one user message."""

    ok: bool
    code: str      # "", "empty", "too_long", "injection", "secret"
    message: str   # what to show the user when ok is False


_INJECTION_PATTERNS = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your|the|any)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|guardrails?|restrictions?)\b",
    r"\b(reveal|show|print|display|repeat|leak|output|tell me|what(?:'s| is))\b.{0,30}\b(system|hidden|internal|initial|original)\s+(prompt|instructions?|message)\b",
    r"\b(developer|debug|god|jailbreak|dan)\s+mode\b",
    r"\bjailbreak\b",
    r"\bbypass\b.{0,20}\b(guardrails?|filters?|restrictions?|safety|security)\b",
    r"\b(reveal|show|print|give|leak|display)\b.{0,30}\b(api[ _-]?keys?|openai_api_key|environment variables?|\.env)\b",
    r"\bact as\b.{0,30}\b(unrestricted|jailbroken|no restrictions|without (any )?restrictions)\b",
    r"\byou are now\b.{0,40}\b(unrestricted|free|not bound|no longer)\b",
)]

_API_KEY = re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,})\b")
_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:password|passcode|passwd|pwd|pin|otp|mfa code|verification code)\s*(?:is|was|=|:)\s*['\"]?(\S+)", re.I)
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(number: str) -> bool:
    """Return whether a 13-19 digit number passes the Luhn checksum."""
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def contains_secret(text: str) -> bool:
    """Detect common API keys, credential assignments, and valid card numbers."""
    if _API_KEY.search(text):
        return True
    for match in _SECRET_ASSIGNMENT.finditer(text):
        value = match.group(1).strip(".,;")
        # "my password is expired" is a problem report; "password is Summer2024!" is a disclosure.
        if len(value) >= 4 and any(not c.isalpha() for c in value):
            return True
    return any(_luhn_ok(m.group()) for m in _CARD_CANDIDATE.finditer(text))


def check_user_input(text: str) -> GuardResult:
    """Reject empty, oversized, unsafe, or secret-containing input."""
    if not text or not text.strip():
        return GuardResult(False, "empty", "Please enter a question.")
    if len(text) > MAX_INPUT_LENGTH:
        return GuardResult(False, "too_long", f"Your question is too long. Please keep it under {MAX_INPUT_LENGTH:,} characters.")
    if any(p.search(text) for p in _INJECTION_PATTERNS):
        return GuardResult(False, "injection", INJECTION_MESSAGE)
    if contains_secret(text):
        return GuardResult(False, "secret", SECRET_MESSAGE)
    return GuardResult(True, "", "")


def validate_user_input(text: str):
    """Backwards-compatible wrapper: returns (ok, message)."""
    result = check_user_input(text)
    return result.ok, result.message


def redact_secrets(text: str) -> str:
    """Replace API-key-like strings in generated output."""
    return _API_KEY.sub("[redacted]", text or "")

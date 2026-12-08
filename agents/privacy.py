"""PII redaction applied before any complaint text is sent to the LLM.

Strips emails, phone numbers, registration/roll numbers and government ID
numbers, replacing them with typed placeholders so the model still sees the
structure of the complaint without seeing personal data.
"""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]{2,}")),
    ("PHONE", re.compile(r"(?:(?:\+|00)?91[\s-]?)?\b[6-9]\d{9}\b")),
    ("PHONE", re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("REG_NO", re.compile(r"\b\d{2}[A-Za-z]{2,5}\d{3,5}\b")),
    ("REG_NO", re.compile(r"\b[A-Z]{2,5}[/-]?\d{3,6}\b")),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return ``(redacted_text, found_types)``.

    ``found_types`` is the sorted set of placeholder names that were applied and
    is surfaced in the agent trace to prove redaction happened.
    """
    redacted = text or ""
    found: set[str] = set()
    for label, pattern in _PATTERNS:
        redacted, count = pattern.subn(f"[{label}]", redacted)
        if count:
            found.add(label)
    return redacted, sorted(found)

"""Heuristic fallback engine — the safety net when the LLM is unavailable.

This is the original keyword classifier, cleaned up and extended. It is used
when the API key is missing, the call times out, is rate-limited, or returns
unparseable JSON after all retries.
"""
from __future__ import annotations

from models import CATEGORIES

# Ordered keyword → department rules (first match wins).
CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Finance", ("fee", "fees", "payment", "refund", "scholarship", "financial", "tuition", "instalment", "installment", "invoice", "fine")),
    ("Hostel Management", ("hostel", "warden", "accommodation", "roommate", "mess", "dormitory", "dorm", "laundry", "water supply")),
    ("Library", ("library", "book", "journal", "borrow", "catalogue", "catalog", "reading room", "study room")),
    ("Technical Support", ("technical", "computer", "laptop", "internet", "wifi", "wi-fi", "network", "system", "server", "portal login", "password reset", "software")),
    ("Academic Support", ("attendance", "academic", "course", "grade", "grades", "marks", "exam", "examination", "result", "hall ticket", "timetable", "faculty", "lecture", "re-evaluation", "revaluation", "transcript", "eduserve", "student portal")),
    ("General", ("administration", "admin", "office", "certificate", "bonafide", "placement", "job", "career", "internship", "id card", "transport", "canteen", "cafeteria")),
]

# Priority keyword buckets.
HIGH_KEYWORDS = ("urgent", "emergency", "immediately", "critical", "asap urgent", "life threatening", "unsafe", "danger")
MEDIUM_KEYWORDS = ("soon", "asap", "today", "tomorrow", "this week", "quickly", "priority")
LOW_SENTIMENT_KEYWORDS = ("thank", "thanks", "appreciate", "great")
NEGATIVE_KEYWORDS = ("angry", "frustrat", "disappoint", "worst", "terrible", "unacceptable", "annoyed", "upset", "complaint")

# Sensitive-topic keywords that must always reach a human.
SENSITIVE_KEYWORDS = (
    "harassment", "harassed", "harassing", "ragging", "ragged", "bully", "bullying",
    "suicide", "suicidal", "self harm", "self-harm", "depression", "mental health",
    "anxiety", "panic attack", "threat", "threatened", "threatening", "abuse",
    "abusive", "assault", "molest", "sexual", "stalking", "stalker", "discrimination",
    "discriminated", "casteist", "caste", "communal", "racist", "sexist", "blackmail",
    "extortion", "drugs", "weapon", "violence", "unsafe", "hazing",
)

FALLBACK_CONFIDENCE = 0.5
FALLBACK_REASONING = "Fallback rules used"


def classify_category(text: str) -> str:
    """Return the canonical department for ``text`` (defaults to General)."""
    lowered = (text or "").lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            if category in CATEGORIES:
                return category
    return "General"


def classify_priority(text: str) -> str:
    """High on urgency words, Medium on soon-ish words, else Low."""
    lowered = (text or "").lower()
    if any(keyword in lowered for keyword in HIGH_KEYWORDS):
        return "High"
    if any(keyword in lowered for keyword in MEDIUM_KEYWORDS):
        return "Medium"
    return "Low"


def classify_sentiment(text: str) -> str:
    """Very small lexicon-based sentiment used in fallback mode."""
    lowered = (text or "").lower()
    if any(keyword in lowered for keyword in NEGATIVE_KEYWORDS):
        return "negative"
    if any(keyword in lowered for keyword in LOW_SENTIMENT_KEYWORDS):
        return "positive"
    return "neutral"


def detect_sensitive(text: str) -> list[str]:
    """Return the sensitive keywords found in ``text`` (empty when none)."""
    lowered = (text or "").lower()
    return [keyword for keyword in SENSITIVE_KEYWORDS if keyword in lowered]


def template_reply(category: str, priority: str, policy_snippet: str = "") -> str:
    """Deterministic reply used when the LLM cannot draft one."""
    policy_line = f"\n\nRelevant policy: {policy_snippet}" if policy_snippet else ""
    return (
        f"Thank you for reaching out to the {category} team. "
        f"We have logged your complaint and flagged it as {priority} priority.\n\n"
        f"A staff member will review it shortly and respond with the next steps."
        f"{policy_line}\n\n"
        "If your situation is urgent or involves your safety, please contact the "
        "college helpline immediately."
    )


def template_steps(category: str, priority: str) -> list[str]:
    """Deterministic next steps used when the LLM cannot propose any."""
    steps = [f"Verify the complaint details with the {category} office."]
    if priority == "High":
        steps.insert(0, "Acknowledge the complaint to the student within 24 hours.")
    steps.append("Confirm the resolution with the student before closing.")
    return steps

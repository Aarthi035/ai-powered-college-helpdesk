"""Pydantic schemas validating every LLM structured output.

Each model coerces free-form LLM strings into the canonical vocabulary used by
the rest of the application, so downstream code never has to guess.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from models import CATEGORIES, PRIORITIES

SENTIMENTS = ["negative", "neutral", "positive"]

# Loose aliases the LLM may emit, mapped onto canonical categories.
_CATEGORY_ALIASES = {
    "finance": "Finance",
    "fees": "Finance",
    "fee": "Finance",
    "accounts": "Finance",
    "academic": "Academic Support",
    "academic support": "Academic Support",
    "exams": "Academic Support",
    "exam": "Academic Support",
    "results": "Academic Support",
    "student portal support": "Academic Support",
    "technical": "Technical Support",
    "technical support": "Technical Support",
    "it": "Technical Support",
    "it support": "Technical Support",
    "hostel": "Hostel Management",
    "hostel management": "Hostel Management",
    "accommodation": "Hostel Management",
    "library": "Library",
    "general": "General",
    "administration": "General",
    "other": "General",
}


def normalise_category(value: str) -> str:
    """Map a free-form category string onto a canonical department name."""
    key = (value or "").strip().lower()
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    for canonical in CATEGORIES:
        if canonical.lower() == key:
            return canonical
    return "General"


def normalise_priority(value: str) -> str:
    """Map a free-form priority string onto High / Medium / Low."""
    key = (value or "").strip().lower()
    for canonical in PRIORITIES:
        if canonical.lower() == key:
            return canonical
    return "Low"


class TriageResult(BaseModel):
    """Output of the Triage agent."""

    category: str = Field(description="One of the canonical college departments")
    priority: str = Field(description="High, Medium or Low")
    sentiment: str = Field(default="neutral", description="negative, neutral or positive")
    confidence: float = Field(ge=0.0, le=1.0, description="0-1 confidence in the triage")
    reasoning: str = Field(default="", description="One-line justification")

    @field_validator("category")
    @classmethod
    def _cat(cls, v: str) -> str:
        return normalise_category(v)

    @field_validator("priority")
    @classmethod
    def _prio(cls, v: str) -> str:
        return normalise_priority(v)

    @field_validator("sentiment")
    @classmethod
    def _sent(cls, v: str) -> str:
        v = (v or "neutral").strip().lower()
        return v if v in SENTIMENTS else "neutral"


class ResolutionResult(BaseModel):
    """Output of the Resolution agent (draft reply + suggested steps)."""

    draft_reply: str = Field(description="Warm, specific reply addressed to the student")
    resolution_steps: list[str] = Field(
        default_factory=list, description="2-5 concrete next steps for staff"
    )

    @field_validator("resolution_steps", mode="before")
    @classmethod
    def _steps(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [line.strip(" -•\t") for line in v.splitlines() if line.strip()]
        return [str(item).strip() for item in v]  # type: ignore[union-attr]


class CriticResult(BaseModel):
    """Output of the Critic / Reflection agent."""

    verdict: str = Field(default="pass", description="pass or fail")
    feedback: str = Field(default="", description="What is wrong and how to fix it")
    issues: list[str] = Field(default_factory=list, description="Specific problems found")

    @field_validator("verdict")
    @classmethod
    def _verdict(cls, v: str) -> str:
        return "fail" if (v or "").strip().lower().startswith("fail") else "pass"


class SupervisorDecision(BaseModel):
    """Routing decision made by the Supervisor agent."""

    next_action: str = Field(default="proceed", description="retry, escalate or proceed")
    reason: str = Field(default="", description="Why this route was chosen")

    @field_validator("next_action")
    @classmethod
    def _action(cls, v: str) -> str:
        v = (v or "proceed").strip().lower()
        return v if v in {"retry", "escalate", "proceed"} else "proceed"


class EscalationResult(BaseModel):
    """Output of the Escalation / Ethics agent."""

    needs_human: bool = Field(default=False, description="True when a human must handle this")
    reason: str = Field(default="", description="Why escalation is required")
    sensitive_terms: list[str] = Field(default_factory=list, description="Trigger words found")

    @field_validator("sensitive_terms", mode="before")
    @classmethod
    def _terms(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return [str(item).strip() for item in v]  # type: ignore[union-attr]

    @field_validator("needs_human", mode="before")
    @classmethod
    def _flag(cls, v: object) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in {"true", "yes", "1"}
        return bool(v)

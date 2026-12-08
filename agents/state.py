"""Typed shared state for the agent graph.

``trace`` uses ``operator.add`` as its reducer so that parallel branches
(Resolution and Duplicate Check) can each append their own trace entries and
LangGraph will merge them instead of raising an "invalid concurrent update".
"""
from __future__ import annotations

from operator import add
from typing import Annotated, Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """The single shared memory passed between every agent node."""

    # --- intake ---
    complaint_id: Optional[int]
    complaint_text: str
    student_id: Optional[int]
    department: str

    # --- triage agent ---
    category: str
    priority: str
    sentiment: str
    confidence: float
    ai_reasoning: str

    # --- resolution agent (tools) ---
    similar_cases: list[dict[str, Any]]
    policy_context: list[dict[str, Any]]
    draft_reply: str
    resolution_steps: list[str]

    # --- duplicate check (parallel branch) ---
    duplicate_of: Optional[int]
    duplicate_score: float

    # --- critic / reflection agent ---
    critic_verdict: str  # pass / fail
    critic_feedback: str
    iterations: int
    reflection_notes: str

    # --- escalation / ethics agent ---
    needs_human: bool
    escalation_reason: str
    sensitive_terms: list[str]

    # --- routing / notifier ---
    assigned_staff: Optional[int]

    # --- meta / observability ---
    needs_review: bool
    human_approved: bool
    mode: str  # llm / fallback
    next_action: str  # retry / escalate / proceed
    failure_reason: Optional[str]
    latency: float
    tokens: int
    retries: int
    trace: Annotated[list[dict[str, Any]], add]

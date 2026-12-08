"""Graph wiring, LLM-mode execution and the API-failure fallback path."""
from __future__ import annotations

import json

import pytest

from agents import fallback_rules
from agents import graph as graph_module
from agents import llm as llm_module
from config import Config
from extensions import db
from models import Complaint

TRIAGE_JSON = {
    "category": "Hostel Management",
    "priority": "High",
    "sentiment": "negative",
    "confidence": 0.93,
    "reasoning": "Housing defect with a safety risk.",
}
RESOLUTION_JSON = {
    "draft_reply": "Thank you for reporting the leak. Maintenance will attend to it within 4 hours.",
    "resolution_steps": ["Log the repair", "Inspect the ceiling", "Confirm with the student"],
}
CRITIC_JSON = {"verdict": "pass", "feedback": "Grounded in the hostel maintenance policy.", "issues": []}
SUPERVISOR_JSON = {"next_action": "proceed", "reason": "Critic approved the draft."}
ESCALATION_JSON = {"needs_human": False, "reason": "", "sensitive_terms": []}


class _FakeResponse:
    """Minimal stand-in for a LangChain ``AIMessage``."""

    def __init__(self, content: str, tokens: int = 42) -> None:
        self.content = content
        self.usage_metadata = {"total_tokens": tokens}


class _ScriptedModel:
    """Offline model returning a canned payload for the calling agent.

    The agent is identified by a marker inside its system prompt, which is how
    the real pipeline distinguishes triage from resolution from critic.
    """

    def __init__(self, responses: dict[str, dict]) -> None:
        self.responses = responses
        self.user_prompts: list[str] = []

    def invoke(self, messages):
        system = messages[0].content
        self.user_prompts.append(messages[1].content)
        for marker, payload in self.responses.items():
            if marker in system:
                return _FakeResponse(json.dumps(payload))
        raise AssertionError(f"unscripted system prompt: {system[:60]!r}")


class _BrokenModel:
    """Model that fails the way a rate-limited or offline provider does."""

    def invoke(self, messages):
        raise RuntimeError("503 service unavailable")


@pytest.fixture
def enable_llm(monkeypatch):
    """Turn the LLM path on with a scripted, fully offline model."""
    model = _ScriptedModel(
        {
            "TRIAGE agent": TRIAGE_JSON,
            "RESOLUTION agent": RESOLUTION_JSON,
            "CRITIC (reflection)": CRITIC_JSON,
            "SUPERVISOR agent": SUPERVISOR_JSON,
            "ESCALATION & ETHICS": ESCALATION_JSON,
        }
    )
    monkeypatch.setattr(Config, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(Config, "LLM_MAX_RETRIES", 0)
    monkeypatch.setattr(llm_module, "get_chat_model", lambda: model)
    llm_module.reset_model_cache()
    yield model
    llm_module.reset_model_cache()


@pytest.fixture
def break_llm(monkeypatch):
    """Configure a key (so the LLM path is attempted) but make every call fail."""
    monkeypatch.setattr(Config, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(Config, "LLM_MAX_RETRIES", 0)
    monkeypatch.setattr(llm_module, "get_chat_model", lambda: _BrokenModel())
    llm_module.reset_model_cache()
    yield
    llm_module.reset_model_cache()


def _node_names(graph) -> set[str]:
    """Node names of a compiled graph."""
    return set(graph.get_graph().nodes)


# ----------------------------------------------------------------------- wiring
def test_graph_contains_every_agent_node():
    names = _node_names(graph_module.build_graph())

    assert set(graph_module.NODE_NAMES) <= names


def test_supervisor_routes_back_to_resolution_only_on_retry():
    route = graph_module._route_after_supervisor

    assert route({"next_action": "retry"}) == "resolution"
    assert route({"next_action": "escalate"}) == "escalation"
    assert route({"next_action": "proceed"}) == "escalation"
    assert route({}) == "escalation"


# ------------------------------------------------------------------- LLM happy path
def test_llm_run_classifies_persists_and_traces(enable_llm, make_user, make_complaint):
    student = make_user("student")
    make_user("staff", department="Hostel Management", username="hostel_staff1")
    complaint = make_complaint(
        "The ceiling in my hostel room is leaking badly and the socket sparks.", student_id=student.id
    )

    result = graph_module.run_agent(
        complaint.content, student_id=student.id, complaint_id=complaint.id, record=False
    )

    assert result["mode"] == "llm"
    assert result["category"] == "Hostel Management"
    assert result["priority"] == "High"
    assert result["critic_verdict"] == "pass"
    assert result["needs_human"] is False

    agents = {entry["agent"] for entry in result["trace"]}
    assert {
        "Intake Agent",
        "Triage Agent",
        "Resolution Agent",
        "Duplicate Check Agent",
        "Critic Agent",
        "Supervisor Agent",
        "Escalation Agent",
        "Routing Agent",
    } <= agents

    stored = db.session.get(Complaint, complaint.id)
    db.session.refresh(stored)
    assert stored.department == "Hostel Management"
    assert stored.mode == "llm"
    assert stored.draft_reply == RESOLUTION_JSON["draft_reply"]
    assert stored.needs_human is False
    assert stored.status == "assigned"  # a hostel staff member exists
    assert stored.staff_id is not None
    assert stored.agent_trace


def test_intake_redacts_pii_before_any_model_call(enable_llm, make_user, make_complaint):
    student = make_user("student")
    complaint = make_complaint("My hostel room leaks.", student_id=student.id)
    text = "Contact me at alice@college.edu or 9876543210 about my hostel room."

    result = graph_module.run_agent(text, student_id=student.id, complaint_id=complaint.id, record=False)

    assert "[EMAIL]" in result["complaint_text"]
    assert "[PHONE]" in result["complaint_text"]
    assert "alice@college.edu" not in result["complaint_text"]
    assert all("alice@college.edu" not in prompt for prompt in enable_llm.user_prompts)


# ---------------------------------------------------------------- API failure path
def test_api_failure_degrades_to_keyword_rules(break_llm, make_user, make_complaint):
    student = make_user("student")
    make_user("staff", department="Library", username="library_staff1")
    content = "The reading room air conditioning is broken and I cannot study there."
    complaint = make_complaint(content, student_id=student.id)

    result = graph_module.run_agent(content, student_id=student.id, complaint_id=complaint.id, record=False)

    assert result["mode"] == "fallback"
    assert result["category"] == "Library"
    assert result["confidence"] == fallback_rules.FALLBACK_CONFIDENCE
    assert result["ai_reasoning"] == fallback_rules.FALLBACK_REASONING
    assert result["critic_verdict"] == "skipped"
    assert result["failure_reason"]

    stored = db.session.get(Complaint, complaint.id)
    db.session.refresh(stored)
    assert stored.mode == "fallback"
    assert stored.needs_review is True
    assert stored.status == "assigned"


def test_sensitive_case_escalates_without_auto_reply(break_llm, make_user, make_complaint):
    """The safety net must hold even when the model is completely unavailable."""
    student = make_user("student")
    make_user("staff", department="Hostel Management", username="hostel_staff1")
    content = "A group of seniors is harassing and threatening me in the hostel corridor every night."
    complaint = make_complaint(content, student_id=student.id)

    result = graph_module.run_agent(content, student_id=student.id, complaint_id=complaint.id, record=False)

    assert result["mode"] == "fallback"
    assert result["needs_human"] is True
    assert result["priority"] == "High"  # sensitive cases are forced to High
    assert result["draft_reply"] == ""  # never auto-reply to a sensitive case
    assert "harass" in " ".join(result["sensitive_terms"])

    stored = db.session.get(Complaint, complaint.id)
    db.session.refresh(stored)
    assert stored.needs_human is True
    assert stored.status == "ai_review"
    assert stored.staff_id is None  # escalated cases are never auto-assigned
    assert not stored.draft_reply

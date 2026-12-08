"""LangGraph nodes — one function per agent in the pipeline.

Flow:
    Intake -> Triage -> {Resolution, Duplicate Check} -> Critic -> Supervisor
          -> [retry loop | escalation] -> Escalation -> Route & Notify -> END

Each node returns a partial state update. Only ``trace`` uses a reducer
(``operator.add``), so the two parallel branches can append safely; every other
key is written by a single node to avoid concurrent-update conflicts.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Optional

from agents import fallback_rules
from agents import tools as agent_tools
from agents.llm import call_structured, llm_configured
from agents.privacy import redact_pii
from agents.prompts import (
    CRITIC_SYSTEM,
    ESCALATION_SYSTEM,
    RESOLUTION_SYSTEM,
    SUPERVISOR_SYSTEM,
    TRIAGE_SYSTEM,
)
from agents.schemas import (
    CriticResult,
    EscalationResult,
    ResolutionResult,
    SupervisorDecision,
    TriageResult,
)
from agents.state import AgentState
from agents.tracing import trace_entry
from config import Config
from extensions import db
from models import Complaint


def _clip(value: Any, limit: int = 500) -> str:
    """JSON-encode a tool result and truncate it for the trace panel."""
    try:
        text = json.dumps(value, default=str)
    except Exception:
        text = str(value)
    return text[:limit] + ("..." if len(text) > limit else "")


def _run_tool(
    tool_obj: Any,
    payload: dict[str, Any],
    agent: str,
    step: str = "tool",
) -> tuple[Any, dict[str, Any]]:
    """Invoke a LangChain tool and return ``(result, trace_entry)``."""
    started = time.perf_counter()
    status = "ok"
    detail: Optional[str] = None
    try:
        result = tool_obj.invoke(payload)
    except Exception as exc:  # a failing tool must never crash the graph
        result = None
        status = "error"
        detail = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - started
    entry = trace_entry(
        step,
        agent,
        status=status,
        latency=latency,
        tool=getattr(tool_obj, "name", str(tool_obj)),
        input=_clip(payload, 200),
        output=_clip(result, 400),
        detail=detail,
    )
    return result, entry


# --------------------------------------------------------------------- intake
def intake_node(state: AgentState) -> dict[str, Any]:
    """Normalise the complaint and redact PII before any LLM sees it."""
    text = state.get("complaint_text", "") or ""
    redacted, found = redact_pii(text)
    entries = [trace_entry("input", "Intake Agent", detail=f"Received {len(text)} characters")]
    if found:
        entries.append(
            trace_entry(
                "privacy",
                "Intake Agent",
                detail=f"Redacted before LLM: {', '.join(found)}",
                redacted=found,
            )
        )
    return {
        "complaint_text": redacted,
        "iterations": 0,
        "mode": "llm",
        "needs_human": False,
        "needs_review": False,
        "human_approved": False,
        "reflection_notes": "",
        "trace": entries,
    }


# --------------------------------------------------------------------- triage
def _triage_prompt(text: str, history: dict[str, Any]) -> str:
    return (
        f"Complaint:\n{text}\n\n"
        f"Student history (JSON): {json.dumps(history, default=str)}"
    )


def triage_node(state: AgentState) -> dict[str, Any]:
    """Classify category, priority and sentiment (LLM first, rules as backup)."""
    text = state.get("complaint_text", "") or ""
    entries: list[dict[str, Any]] = []

    history, entry = _run_tool(
        agent_tools.get_student_history,
        {"student_id": int(state.get("student_id") or 0)},
        "Triage Agent",
    )
    entries.append(entry)

    result = None
    if llm_configured():
        result = call_structured(TRIAGE_SYSTEM, _triage_prompt(text, history or {}), TriageResult)

    if result is not None and result.ok:
        triage: TriageResult = result.data  # type: ignore[assignment]
        entries.append(
            trace_entry(
                "triage",
                "Triage Agent",
                latency=result.latency,
                tokens=result.tokens,
                attempts=result.attempts,
                mode="llm",
                detail=(
                    f"{triage.category} / {triage.priority} / {triage.sentiment} "
                    f"(confidence {triage.confidence:.2f}) — {triage.reasoning}"
                ),
            )
        )
        return {
            "category": triage.category,
            "priority": triage.priority,
            "sentiment": triage.sentiment,
            "confidence": float(triage.confidence),
            "ai_reasoning": triage.reasoning or f"Classified as {triage.category}",
            "department": triage.category,
            "mode": "llm",
            "trace": entries,
        }

    reason = result.error if result is not None else "no_api_key"
    category = fallback_rules.classify_category(text)
    priority = fallback_rules.classify_priority(text)
    sentiment = fallback_rules.classify_sentiment(text)
    entries.append(
        trace_entry(
            "triage",
            "Triage Agent",
            status="fallback",
            latency=result.latency if result else 0.0,
            attempts=result.attempts if result else 0,
            mode="fallback",
            failure_reason=reason,
            detail=f"LLM unavailable ({reason}); keyword rules -> {category} / {priority} / {sentiment}",
        )
    )
    return {
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "confidence": fallback_rules.FALLBACK_CONFIDENCE,
        "ai_reasoning": fallback_rules.FALLBACK_REASONING,
        "department": category,
        "mode": "fallback",
        "failure_reason": reason,
        "trace": entries,
    }


# ----------------------------------------------------------------- resolution
def _resolution_prompt(state: AgentState) -> str:
    similar = state.get("similar_cases") or []
    policy = state.get("policy_context") or []
    similar_text = "\n".join(
        f"- #{case.get('complaint_id')} [{case.get('category')}/{case.get('status')}] "
        f"(similarity {case.get('similarity')}): {case.get('resolution') or 'no recorded resolution'}"
        for case in similar
    ) or "None found."
    policy_text = "\n\n".join(
        f"[{item.get('source')} > {item.get('heading')}] {item.get('text')}" for item in policy
    ) or "No policy excerpt found."
    feedback = state.get("critic_feedback")
    retry_note = f"\n\nThe reviewer rejected a previous draft. Fix this: {feedback}" if feedback else ""
    return (
        f"Complaint:\n{state.get('complaint_text', '')}\n\n"
        f"Triage: category={state.get('category')}, priority={state.get('priority')}, "
        f"sentiment={state.get('sentiment')}\n\n"
        f"Similar past cases:\n{similar_text}\n\n"
        f"Policy context:\n{policy_text}{retry_note}"
    )


def resolution_node(state: AgentState) -> dict[str, Any]:
    """Retrieve similar cases + policy, then draft a reply (tools first)."""
    text = state.get("complaint_text", "") or ""
    category = state.get("category") or "General"
    priority = state.get("priority") or "Low"
    entries: list[dict[str, Any]] = []

    similar, entry = _run_tool(
        agent_tools.search_similar_complaints,
        {"text": text, "exclude_id": int(state.get("complaint_id") or 0)},
        "Resolution Agent",
    )
    entries.append(entry)
    policy, entry = _run_tool(agent_tools.search_policy_kb, {"query": text}, "Resolution Agent")
    entries.append(entry)

    similar = similar or []
    policy = policy or []
    base: dict[str, Any] = {"similar_cases": similar, "policy_context": policy}

    if state.get("mode") == "llm" and llm_configured():
        result = call_structured(RESOLUTION_SYSTEM, _resolution_prompt(state), ResolutionResult)
        if result.ok:
            resolution: ResolutionResult = result.data  # type: ignore[assignment]
            entries.append(
                trace_entry(
                    "resolution",
                    "Resolution Agent",
                    latency=result.latency,
                    tokens=result.tokens,
                    attempts=result.attempts,
                    mode="llm",
                    detail=(
                        f"Drafted a {len(resolution.draft_reply)}-char reply grounded in "
                        f"{len(policy)} policy excerpt(s) and {len(similar)} similar case(s)"
                    ),
                )
            )
            base.update(
                {
                    "draft_reply": resolution.draft_reply,
                    "resolution_steps": resolution.resolution_steps,
                    "trace": entries,
                }
            )
            return base
        entries.append(
            trace_entry(
                "resolution",
                "Resolution Agent",
                status="fallback",
                latency=result.latency,
                tokens=result.tokens,
                failure_reason=result.error,
                detail=f"LLM drafting failed ({result.error}); using template reply",
            )
        )
        snippet = policy[0]["text"][:300] if policy else ""
        base.update(
            {
                "draft_reply": fallback_rules.template_reply(category, priority, snippet),
                "resolution_steps": fallback_rules.template_steps(category, priority),
                "mode": "fallback",
                "failure_reason": result.error,
                "trace": entries,
            }
        )
        return base

    snippet = policy[0]["text"][:300] if policy else ""
    entries.append(
        trace_entry(
            "resolution",
            "Resolution Agent",
            status="fallback",
            mode="fallback",
            detail="Fallback mode: template reply + top policy snippet (no LLM call)",
        )
    )
    base.update(
        {
            "draft_reply": fallback_rules.template_reply(category, priority, snippet),
            "resolution_steps": fallback_rules.template_steps(category, priority),
            "trace": entries,
        }
    )
    return base


# ------------------------------------------------------------ duplicate check
def duplicate_check_node(state: AgentState) -> dict[str, Any]:
    """Parallel branch: flag the complaint as a probable duplicate."""
    text = state.get("complaint_text", "") or ""
    cases, entry = _run_tool(
        agent_tools.search_similar_complaints,
        {"text": text, "exclude_id": int(state.get("complaint_id") or 0)},
        "Duplicate Check Agent",
    )
    cases = cases or []
    duplicate_of: Optional[int] = None
    score = 0.0
    if cases:
        top = max(cases, key=lambda item: item.get("similarity", 0.0))
        score = float(top.get("similarity", 0.0))
        if score >= agent_tools.SIMILARITY_THRESHOLD:
            duplicate_of = top.get("complaint_id")
    if entry.get("status") == "ok":
        entry["detail"] = (
            f"{len(cases)} similar case(s); top similarity {score:.2f}"
            + (f" — probable duplicate of #{duplicate_of}" if duplicate_of else "")
        )
    return {"duplicate_of": duplicate_of, "duplicate_score": round(score, 4), "trace": [entry]}


# --------------------------------------------------------------------- critic
def _critic_prompt(state: AgentState) -> str:
    return (
        f"Complaint:\n{state.get('complaint_text', '')}\n\n"
        f"Triage: category={state.get('category')}, priority={state.get('priority')}, "
        f"sentiment={state.get('sentiment')}, confidence={state.get('confidence')}\n"
        f"Triage reasoning: {state.get('ai_reasoning')}\n\n"
        f"Draft reply:\n{state.get('draft_reply', '')}\n\n"
        f"Proposed steps: {state.get('resolution_steps')}"
    )


def critic_node(state: AgentState) -> dict[str, Any]:
    """Reflection agent: review triage + draft for correctness, tone and bias."""
    iterations = int(state.get("iterations", 0) or 0)
    if state.get("mode") != "llm":
        return {
            "critic_verdict": "skipped",
            "critic_feedback": "",
            "iterations": iterations,
            "trace": [
                trace_entry(
                    "critic",
                    "Critic Agent",
                    status="skipped",
                    detail="Fallback mode: self-review skipped, flagged for human review",
                )
            ],
        }

    result = call_structured(CRITIC_SYSTEM, _critic_prompt(state), CriticResult)
    iterations += 1

    if result.ok:
        review: CriticResult = result.data  # type: ignore[assignment]
        verdict = review.verdict
        feedback = review.feedback
        confidence = float(state.get("confidence") or 0.0)
        if confidence < Config.AGENT_CONFIDENCE_THRESHOLD and verdict == "pass":
            verdict = "fail"
            feedback = (
                f"Confidence {confidence:.2f} is below the {Config.AGENT_CONFIDENCE_THRESHOLD} "
                f"threshold. {feedback}"
            ).strip()
        notes = (state.get("reflection_notes") or "").strip()
        notes = f"{notes}\nIteration {iterations}: {verdict} — {feedback[:200]}".strip()
        return {
            "critic_verdict": verdict,
            "critic_feedback": feedback,
            "iterations": iterations,
            "reflection_notes": notes,
            "trace": [
                trace_entry(
                    "critic",
                    "Critic Agent",
                    status="pass" if verdict == "pass" else "fail",
                    latency=result.latency,
                    tokens=result.tokens,
                    attempts=result.attempts,
                    mode="llm",
                    detail=f"Verdict: {verdict}. {feedback[:300]}",
                )
            ],
        }

    return {
        "critic_verdict": "skipped",
        "critic_feedback": "",
        "iterations": iterations,
        "mode": "fallback",
        "failure_reason": result.error,
        "trace": [
            trace_entry(
                "critic",
                "Critic Agent",
                status="fallback",
                latency=result.latency,
                failure_reason=result.error,
                detail=f"LLM failed ({result.error}); critic skipped, flagged for human review",
            )
        ],
    }


# ----------------------------------------------------------------- supervisor
def _supervisor_prompt(state: AgentState) -> str:
    return (
        f"Complaint:\n{state.get('complaint_text', '')}\n\n"
        f"Critic verdict: {state.get('critic_verdict')}\n"
        f"Critic feedback: {state.get('critic_feedback')}\n"
        f"Iterations used: {state.get('iterations')} of {Config.AGENT_MAX_ITERATIONS}\n"
        f"Confidence: {state.get('confidence')}"
    )


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """Decide the next hop: retry the resolution, escalate, or continue."""
    verdict = state.get("critic_verdict", "skipped")
    iterations = int(state.get("iterations", 0) or 0)
    max_iterations = Config.AGENT_MAX_ITERATIONS
    mode = state.get("mode", "llm")

    if mode == "llm" and verdict == "fail" and iterations < max_iterations:
        result = call_structured(SUPERVISOR_SYSTEM, _supervisor_prompt(state), SupervisorDecision)
        if result.ok and result.data.next_action == "escalate":  # type: ignore[union-attr]
            action = "escalate"
            reason = result.data.reason or "Supervisor escalated after review"  # type: ignore[union-attr]
        else:
            action = "retry"
            reason = (
                result.data.reason  # type: ignore[union-attr]
                if result.ok and result.data.reason  # type: ignore[union-attr]
                else "Sending the draft back with critic feedback"
            )
    elif mode == "llm" and verdict == "fail":
        action = "proceed"
        reason = f"Retry budget exhausted ({iterations}/{max_iterations}); continuing with review flag"
    elif mode == "fallback":
        action = "proceed"
        reason = "Fallback mode: proceeding to the escalation check"
    else:
        action = "proceed"
        reason = "Critic approved the output; continuing to routing"

    status = "retry" if action == "retry" else ("escalate" if action == "escalate" else "ok")
    return {
        "next_action": action,
        "needs_review": bool(state.get("needs_review")) or action == "proceed" and verdict == "fail",
        "trace": [
            trace_entry(
                "supervisor",
                "Supervisor Agent",
                status=status,
                detail=f"Next action: {action} — {reason}",
            )
        ],
    }


# ----------------------------------------------------------------- escalation
def _escalation_prompt(text: str) -> str:
    return f"Complaint:\n{text}"


def escalation_node(state: AgentState) -> dict[str, Any]:
    """Ethics gate: sensitive cases always reach a human, never auto-replied."""
    text = state.get("complaint_text", "") or ""
    entries: list[dict[str, Any]] = []

    # Keyword detection always runs — it is the safety net that cannot fail.
    keyword_terms = fallback_rules.detect_sensitive(text)
    llm_terms: list[str] = []
    llm_reason = ""

    if state.get("mode") == "llm" and llm_configured():
        result = call_structured(ESCALATION_SYSTEM, _escalation_prompt(text), EscalationResult)
        if result.ok:
            data: EscalationResult = result.data  # type: ignore[assignment]
            llm_terms = data.sensitive_terms
            llm_reason = data.reason
            if not data.needs_human:
                entries.append(
                    trace_entry(
                        "escalation",
                        "Escalation Agent",
                        latency=result.latency,
                        tokens=result.tokens,
                        mode="llm",
                        detail="No sensitive topic detected by the ethics review",
                    )
                )
        else:
            entries.append(
                trace_entry(
                    "escalation",
                    "Escalation Agent",
                    status="fallback",
                    latency=result.latency,
                    failure_reason=result.error,
                    detail=f"Ethics LLM failed ({result.error}); keyword screening only",
                )
            )

    terms = sorted(set(keyword_terms) | set(llm_terms))
    supervisor_escalated = state.get("next_action") == "escalate"
    needs_human = bool(terms) or supervisor_escalated

    update: dict[str, Any] = {}
    if needs_human:
        if terms:
            reason = f"Sensitive topic detected ({', '.join(terms[:5])})."
            if llm_reason:
                reason = f"{reason} {llm_reason}"
        else:
            reason = "Unresolved after the maximum number of review iterations."
        update = {
            "needs_human": True,
            "escalation_reason": reason,
            "sensitive_terms": terms,
            "priority": "High",
            "draft_reply": "",  # never auto-reply to a sensitive case
            "needs_review": True,
        }
        entries.append(
            trace_entry(
                "escalation",
                "Escalation Agent",
                status="escalated",
                detail=f"Escalated to human review: {reason} (auto-reply withheld)",
            )
        )
    else:
        entries.append(
            trace_entry(
                "escalation",
                "Escalation Agent",
                detail="No escalation required; safe for the standard workflow",
            )
        )
        update = {"escalation_reason": "", "sensitive_terms": []}

    update["trace"] = entries
    return update


# -------------------------------------------------------------- route & notify
def routing_node(state: AgentState) -> dict[str, Any]:
    """Pick the least-loaded staff member, persist everything, notify people."""
    entries: list[dict[str, Any]] = []
    complaint_id = state.get("complaint_id")
    department = state.get("department") or state.get("category") or "General"
    needs_human = bool(state.get("needs_human"))
    needs_review = bool(state.get("needs_review")) or state.get("mode") == "fallback"

    workload, entry = _run_tool(
        agent_tools.get_staff_workload, {"department": department}, "Routing Agent"
    )
    entries.append(entry)
    workload = workload or []

    assigned_staff: Optional[int] = None
    if needs_human:
        entries.append(
            trace_entry(
                "routing",
                "Routing Agent",
                status="escalated",
                detail="Sensitive case: no auto-assignment, placed in the human review queue",
            )
        )
    elif workload:
        best = min(workload, key=lambda item: (item.get("open_count", 0), item.get("staff_id", 0)))
        assigned_staff = best.get("staff_id")
        entries.append(
            trace_entry(
                "routing",
                "Routing Agent",
                detail=(
                    f"Assigned to {best.get('username')} — lowest open workload "
                    f"({best.get('open_count')} open complaints)"
                ),
            )
        )
    else:
        entries.append(
            trace_entry(
                "routing",
                "Routing Agent",
                status="warning",
                detail=f"No staff configured for {department}; left unassigned for an admin",
            )
        )

    # Notifications are tool calls too, so they show up in the trace.
    student_id = state.get("student_id")
    if student_id:
        if needs_human:
            message = (
                f"Your complaint #{complaint_id} has been escalated to a human reviewer "
                "for careful, confidential handling."
            )
        else:
            message = (
                f"Your complaint #{complaint_id} was classified as {state.get('category')} "
                f"with {state.get('priority')} priority and assigned to {department}."
            )
        _, note_entry = _run_tool(
            agent_tools.send_notification,
            {"user_id": int(student_id), "message": message},
            "Routing Agent",
            "notify",
        )
        entries.append(note_entry)

    if assigned_staff:
        _, note_entry = _run_tool(
            agent_tools.send_notification,
            {
                "user_id": int(assigned_staff),
                "message": (
                    f"New {state.get('priority')} priority complaint #{complaint_id} "
                    f"is waiting in your {department} queue."
                ),
            },
            "Routing Agent",
            "notify",
        )
        entries.append(note_entry)

    trace = list(state.get("trace", [])) + entries

    complaint = db.session.get(Complaint, complaint_id) if complaint_id else None
    if complaint is not None:
        complaint.category = state.get("category") or complaint.category
        complaint.department = department
        complaint.priority = state.get("priority") or complaint.priority
        complaint.sentiment = state.get("sentiment")
        complaint.confidence = float(state.get("confidence") or 0.0)
        complaint.ai_reasoning = state.get("ai_reasoning")
        complaint.draft_reply = state.get("draft_reply") or ""
        complaint.needs_human = needs_human
        complaint.needs_review = needs_review
        complaint.mode = state.get("mode", "llm")
        complaint.staff_id = assigned_staff
        complaint.status = "ai_review" if needs_human else ("assigned" if assigned_staff else "submitted")
        complaint.agent_trace = trace
        complaint.updated_at = datetime.now()
        db.session.commit()

    return {
        "assigned_staff": assigned_staff,
        "needs_review": needs_review,
        "trace": entries,
    }

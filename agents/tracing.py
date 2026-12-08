"""Agent trace helpers and ``AgentRun`` persistence.

Every node appends one or more entries to ``state["trace"]``. The shape is
stable so the frontend can render the Agent Trace panel generically:

    {"step": "tool", "agent": "Resolution Agent", "tool": "search_policy_kb",
     "status": "ok", "latency": 0.12, "detail": "...", "ts": "..."}
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from extensions import db


def new_run_id() -> str:
    """Unique identifier for one graph execution."""
    return uuid.uuid4().hex[:16]


def trace_entry(
    step: str,
    agent: str,
    *,
    status: str = "ok",
    latency: Optional[float] = None,
    detail: Optional[str] = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build one trace entry, dropping ``None`` values to keep payloads small."""
    entry: dict[str, Any] = {
        "step": step,
        "agent": agent,
        "status": status,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    if latency is not None:
        entry["latency"] = round(float(latency), 3)
    if detail:
        entry["detail"] = detail
    for key, value in extra.items():
        if value is not None:
            entry[key] = value
    return entry


def record_agent_run(
    *,
    run_id: str,
    complaint_id: Optional[int],
    trace: list[dict[str, Any]],
    mode: str,
    status: str = "ok",
    failure_reason: Optional[str] = None,
    latency: float = 0.0,
    tokens: int = 0,
    retries: int = 0,
) -> Any:
    """Persist one ``AgentRun`` row (used by the trace panel and admin KPIs)."""
    from models import AgentRun

    run = AgentRun(
        run_id=run_id,
        complaint_id=complaint_id,
        mode=mode,
        failure_reason=(failure_reason or None),
        steps=len(trace),
        latency=round(float(latency), 3),
        tokens=int(tokens),
        retries=int(retries),
        status=status,
        trace=trace,
    )
    db.session.add(run)
    db.session.commit()
    return run

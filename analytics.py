"""Aggregations for the admin dashboard (KPIs, charts, agent performance).

Kept separate from ``app.py`` so the admin view stays declarative and the
numbers can be unit-tested without a request context.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import func

from extensions import db
from models import CATEGORIES, PRIORITIES, STATUS_FLOW, STATUS_LABELS, AgentRun, Complaint, Feedback

EVAL_SUMMARY = Path(__file__).resolve().parent / "evaluation" / "results" / "summary.json"


def _as_list(rows: list[tuple[Any, int]]) -> list[dict[str, Any]]:
    """Turn ``[(label, count)]`` rows into Chart.js friendly dicts."""
    return [{"label": str(label), "value": int(count)} for label, count in rows]


def kpis() -> dict[str, Any]:
    """Headline metrics shown in the admin KPI cards."""
    total = Complaint.query.count()
    resolved = Complaint.query.filter_by(status="resolved").count()

    durations = [
        (row.resolved_at - row.created_at).total_seconds() / 3600.0
        for row in Complaint.query.filter(
            Complaint.status == "resolved",
            Complaint.resolved_at.isnot(None),
            Complaint.created_at.isnot(None),
        ).all()
    ]
    avg_conf = db.session.query(func.avg(Complaint.confidence)).scalar() or 0.0
    avg_rating = db.session.query(func.avg(Feedback.rating)).scalar()
    escalated = Complaint.query.filter_by(needs_human=True).count()

    runs = AgentRun.query.count()
    fallback_runs = AgentRun.query.filter_by(mode="fallback").count()

    return {
        "total": total,
        "resolved": resolved,
        "open": total - resolved,
        "avg_resolution_hours": round(sum(durations) / len(durations), 1) if durations else 0.0,
        "avg_confidence": round(float(avg_conf), 3),
        "avg_rating": round(float(avg_rating), 2) if avg_rating is not None else None,
        "escalation_rate": round(100.0 * escalated / total, 1) if total else 0.0,
        "fallback_rate": round(100.0 * fallback_runs / runs, 1) if runs else 0.0,
        "runs": runs,
        "avg_retries": round(
            float(db.session.query(func.avg(AgentRun.retries)).scalar() or 0.0), 2
        ),
    }


def category_counts() -> list[dict[str, Any]]:
    """Complaints per category (canonical order, zero-filled)."""
    rows = dict(
        db.session.query(Complaint.category, func.count(Complaint.id))
        .group_by(Complaint.category)
        .all()
    )
    return [{"label": name, "value": int(rows.get(name, 0))} for name in CATEGORIES]


def priority_counts() -> list[dict[str, Any]]:
    """Complaints per priority."""
    rows = dict(
        db.session.query(Complaint.priority, func.count(Complaint.id))
        .group_by(Complaint.priority)
        .all()
    )
    return [{"label": name, "value": int(rows.get(name, 0))} for name in PRIORITIES]


def status_counts() -> list[dict[str, Any]]:
    """Complaints per status, using the human-readable labels."""
    rows = dict(
        db.session.query(Complaint.status, func.count(Complaint.id))
        .group_by(Complaint.status)
        .all()
    )
    return [{"label": STATUS_LABELS.get(name, name), "value": int(rows.get(name, 0))} for name in STATUS_FLOW]


def trend(days: int = 14) -> dict[str, list[Any]]:
    """Daily submitted vs resolved counts for the trend chart."""
    today = datetime.now().date()
    start = today - timedelta(days=days - 1)
    labels = [(start + timedelta(days=offset)).isoformat() for offset in range(days)]

    submitted = {label: 0 for label in labels}
    resolved = {label: 0 for label in labels}

    for created, in db.session.query(Complaint.created_at).all():
        if created and created.date().isoformat() in submitted:
            submitted[created.date().isoformat()] += 1
    for resolved_at, in db.session.query(Complaint.resolved_at).filter(
        Complaint.resolved_at.isnot(None)
    ).all():
        if resolved_at and resolved_at.date().isoformat() in resolved:
            resolved[resolved_at.date().isoformat()] += 1

    return {
        "labels": labels,
        "submitted": [submitted[label] for label in labels],
        "resolved": [resolved[label] for label in labels],
    }


def rating_distribution() -> list[dict[str, Any]]:
    """Feedback counts for each star value (1-5)."""
    rows = dict(
        db.session.query(Feedback.rating, func.count(Feedback.id)).group_by(Feedback.rating).all()
    )
    return [{"label": f"{stars}★", "value": int(rows.get(stars, 0))} for stars in range(1, 6)]


def agent_performance(limit: int = 300) -> list[dict[str, Any]]:
    """Per-agent call count, average latency and fallback/error counts.

    Derived from the trace stored on each ``AgentRun``, so it reflects exactly
    what the Agent Trace panel shows.
    """
    buckets: dict[str, dict[str, Any]] = {}
    runs = AgentRun.query.order_by(AgentRun.created_at.desc()).limit(limit).all()
    for run in runs:
        for entry in run.trace or []:
            agent = entry.get("agent") or "Unknown"
            bucket = buckets.setdefault(
                agent,
                {"agent": agent, "calls": 0, "latency_sum": 0.0, "latency_n": 0, "fallbacks": 0, "errors": 0},
            )
            bucket["calls"] += 1
            if entry.get("latency") is not None:
                bucket["latency_sum"] += float(entry["latency"])
                bucket["latency_n"] += 1
            if entry.get("status") == "fallback":
                bucket["fallbacks"] += 1
            elif entry.get("status") == "error":
                bucket["errors"] += 1

    rows = [
        {
            "agent": bucket["agent"],
            "calls": bucket["calls"],
            "avg_latency_ms": round(1000.0 * bucket["latency_sum"] / bucket["latency_n"], 1)
            if bucket["latency_n"]
            else 0.0,
            "fallbacks": bucket["fallbacks"],
            "errors": bucket["errors"],
        }
        for bucket in buckets.values()
    ]
    rows.sort(key=lambda row: row["calls"], reverse=True)
    return rows


def evaluation_summary() -> Optional[list[dict[str, Any]]]:
    """Load ``evaluation/results/summary.json`` (written by ``evaluate.py``)."""
    if not EVAL_SUMMARY.exists():
        return None
    try:
        payload = json.loads(EVAL_SUMMARY.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, list) else None

"""Long-term memory: reuse of past resolutions, weighted by student feedback.

Past cases are retrieved by :func:`agents.tools.search_similar_complaints`. Each
retrieved case carries a ``weight`` derived from the student's feedback rating,
so a poorly-rated past resolution contributes less to a new draft.
"""
from __future__ import annotations

from typing import Any, Optional

from models import Complaint, User


def feedback_weight(rating: Optional[int]) -> float:
    """Convert a 1-5 star rating into a reuse weight (None = unrated)."""
    if rating is None:
        return 0.9
    if rating >= 4:
        return 1.0
    if rating == 3:
        return 0.8
    return 0.5


def complaint_weight(complaint: Complaint) -> float:
    """Reuse weight for a past complaint based on its feedback rating."""
    feedback = complaint.feedback
    return feedback_weight(feedback.rating if feedback else None)


def past_complaints(exclude_id: Optional[int] = None, limit: int = 400) -> list[Complaint]:
    """Recent complaints used as the similarity corpus."""
    query = Complaint.query
    if exclude_id is not None:
        query = query.filter(Complaint.id != exclude_id)
    return query.order_by(Complaint.created_at.desc()).limit(limit).all()


def student_history(student_id: int, recent: int = 5) -> dict[str, Any]:
    """Aggregate a student's complaint history for triage/duplicate context."""
    complaints = (
        Complaint.query.filter_by(student_id=student_id).order_by(Complaint.created_at.desc()).all()
    )
    categories: list[str] = [c.category for c in complaints if c.category]
    return {
        "total": len(complaints),
        "recent_categories": categories[:recent],
        "resolved": sum(1 for c in complaints if c.status == "resolved"),
        "escalated": sum(1 for c in complaints if c.needs_human),
    }


def resolution_of(complaint: Complaint) -> str:
    """Best available resolution text for a past complaint."""
    return (complaint.response or complaint.draft_reply or "").strip()


def staff_candidates(department: str) -> list[User]:
    """Active staff members who can own complaints for ``department``."""
    return User.query.filter_by(role="staff", department=department).all()

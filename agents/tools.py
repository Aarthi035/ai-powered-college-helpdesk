"""LangChain tools used by the Resolution and Routing agents.

Every tool is decorated with ``@tool`` so it carries a name, a docstring (used
as the tool description) and an inferred argument schema. Tools are called
directly by the graph nodes, which record each call (input, output, latency) in
the agent trace.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from agents import memory, similarity
from agents.notifications import send_notification as _send_notification
from agents.rag import get_index

SIMILARITY_THRESHOLD = 0.6


def _similarity_scores(query: str, documents: list[str]) -> list[float]:
    """TF-IDF cosine similarity of ``query`` against ``documents``.

    Pure Python (see ``agents.similarity``) so no BLAS/OpenMP runtime is loaded
    — that is what makes the tool safe to run from LangGraph worker threads.
    """
    if not documents or not query:
        return [0.0] * len(documents)
    ranked = dict(similarity.rank_similar(query, documents, top_k=len(documents)))
    return [ranked.get(index, 0.0) for index in range(len(documents))]


@tool
def search_similar_complaints(text: str, exclude_id: int = 0) -> list[dict[str, Any]]:
    """Find the top-3 most similar past complaints to help resolve a new one.

    Uses TF-IDF cosine similarity over all previous complaints in the database.
    Each hit is weighted by the student feedback rating of that past resolution,
    so poorly rated resolutions contribute less.

    Args:
        text: The complaint text to find similar past cases for.
        exclude_id: Complaint id to skip (the complaint being analysed itself).

    Returns:
        Up to three dicts with complaint_id, category, status, similarity,
        weight and the past resolution.
    """
    corpus = memory.past_complaints(exclude_id=int(exclude_id) or None)
    if not corpus or not text:
        return []
    documents = [complaint.content or "" for complaint in corpus]
    scores = _similarity_scores(text, documents)
    ranked = sorted(
        range(len(corpus)),
        key=lambda i: scores[i] * memory.complaint_weight(corpus[i]),
        reverse=True,
    )[:3]
    results: list[dict[str, Any]] = []
    for index in ranked:
        complaint = corpus[index]
        results.append(
            {
                "complaint_id": complaint.id,
                "category": complaint.category,
                "status": complaint.status,
                "similarity": round(scores[index], 4),
                "weight": memory.complaint_weight(complaint),
                "resolution": memory.resolution_of(complaint)[:400],
            }
        )
    return results


@tool
def search_policy_kb(query: str) -> list[dict[str, Any]]:
    """Search the college policy knowledge base (fees, hostel, library, exams, IT).

    Performs vector similarity search over the markdown policy documents in the
    ``/knowledge_base`` folder and returns the most relevant passages.

    Args:
        query: Natural-language question or complaint text.

    Returns:
        Up to three dicts with text, source document, heading and score.
    """
    if not query:
        return []
    return get_index().search(query, k=3)


@tool
def get_staff_workload(department: str) -> list[dict[str, Any]]:
    """Count the open complaints assigned to each staff member of a department.

    Args:
        department: Canonical department name, e.g. "Finance".

    Returns:
        One dict per staff member with staff_id, username and open_count
        (complaints not yet resolved).
    """
    from models import Complaint

    workload: list[dict[str, Any]] = []
    for staff in memory.staff_candidates(department):
        open_count = Complaint.query.filter(
            Complaint.staff_id == staff.id, Complaint.status != "resolved"
        ).count()
        workload.append(
            {"staff_id": staff.id, "username": staff.username, "open_count": open_count}
        )
    return sorted(workload, key=lambda item: item["open_count"])


@tool
def get_student_history(student_id: int) -> dict[str, Any]:
    """Summarise a student's complaint history for context.

    Args:
        student_id: The numeric id of the student.

    Returns:
        A dict with total complaints, recent categories, resolved count and the
        number of previously escalated complaints.
    """
    if not student_id:
        return {"total": 0, "recent_categories": [], "resolved": 0, "escalated": 0}
    return memory.student_history(int(student_id))


@tool
def send_notification(user_id: int, message: str) -> dict[str, Any]:
    """Send an in-app notification to a user (mirrored by email if configured).

    Args:
        user_id: The recipient's numeric user id.
        message: The notification body.

    Returns:
        A dict with in_app and email delivery flags.
    """
    if not user_id:
        return {"in_app": False, "email": False}
    return _send_notification(int(user_id), message)


ALL_TOOLS = [
    search_similar_complaints,
    search_policy_kb,
    get_staff_workload,
    get_student_history,
    send_notification,
]

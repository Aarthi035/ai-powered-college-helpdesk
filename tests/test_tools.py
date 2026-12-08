"""Isolated tests for each LangChain tool in ``agents/tools.py``.

Every test drives the tool exactly the way the graph does — through
``tool.invoke(payload)`` — so the argument schema and the return shape are
covered too.
"""
from __future__ import annotations

from agents.tools import (
    get_staff_workload,
    get_student_history,
    search_policy_kb,
    search_similar_complaints,
    send_notification,
)

HOSTEL_TEXT = (
    "The water purifier on the second floor of the hostel is broken "
    "and nobody has repaired it for a week."
)


def test_search_similar_complaints_ranks_best_match(make_complaint):
    hostel = make_complaint(HOSTEL_TEXT, category="Hostel Management")
    make_complaint(
        "My semester fee receipt is not downloadable from the portal and I need it for my visa.",
        category="Finance",
    )
    make_complaint(
        "The library reading room air conditioning is not working and it is impossible to study.",
        category="Library",
    )

    hits = search_similar_complaints.invoke(
        {"text": "The water purifier in the hostel is broken again and needs repair."}
    )

    assert hits, "expected at least one similar complaint"
    assert hits[0]["complaint_id"] == hostel.id
    assert set(hits[0]) >= {"complaint_id", "category", "similarity", "weight", "resolution"}


def test_search_similar_complaints_honours_exclude_id(make_complaint):
    hostel = make_complaint(HOSTEL_TEXT, category="Hostel Management")
    make_complaint("The library reading room is too hot to study.", category="Library")

    hits = search_similar_complaints.invoke(
        {"text": "The water purifier in the hostel is broken again.", "exclude_id": hostel.id}
    )

    assert hostel.id not in {hit["complaint_id"] for hit in hits}


def test_search_similar_complaints_empty_corpus_is_safe(app_ctx):
    assert search_similar_complaints.invoke({"text": "anything at all"}) == []


def test_search_policy_kb_returns_matching_documents(app_ctx):
    hostel_hits = search_policy_kb.invoke({"query": "hostel mess hygiene warden inspection"})
    assert hostel_hits
    assert "hostel_rules" in {hit["source"] for hit in hostel_hits}
    assert set(hostel_hits[0]) >= {"text", "source", "heading", "score"}

    fee_hits = search_policy_kb.invoke({"query": "scholarship refund late fee semester payment"})
    assert fee_hits
    assert "fees" in {hit["source"] for hit in fee_hits}


def test_search_policy_kb_ignores_empty_query(app_ctx):
    assert search_policy_kb.invoke({"query": ""}) == []


def test_get_staff_workload_sorts_by_open_complaints(make_user, make_complaint):
    busy = make_user("staff", department="Finance", username="finance_staff1")
    free = make_user("staff", department="Finance", username="finance_staff2")
    make_user("staff", department="Library", username="library_staff1")

    for index in range(2):
        make_complaint(f"Fee issue number {index}", staff_id=busy.id, status="assigned")
    make_complaint("Already handled fee issue", staff_id=busy.id, status="resolved")

    workload = get_staff_workload.invoke({"department": "Finance"})

    assert [row["staff_id"] for row in workload] == [free.id, busy.id]
    assert [row["open_count"] for row in workload] == [0, 2]


def test_get_student_history_counts_resolved_and_escalated(make_user, make_complaint):
    student = make_user("student")
    make_complaint("Resolved hostel complaint", student_id=student.id, status="resolved", category="Hostel Management")
    make_complaint("Open finance complaint", student_id=student.id, category="Finance")
    make_complaint("Escalated safety complaint", student_id=student.id, needs_human=True, category="General")
    make_complaint("Somebody else's complaint")

    history = get_student_history.invoke({"student_id": student.id})

    assert history["total"] == 3
    assert history["resolved"] == 1
    assert history["escalated"] == 1
    assert "Hostel Management" in history["recent_categories"]


def test_get_student_history_without_id_is_zeroed(app_ctx):
    assert get_student_history.invoke({"student_id": 0}) == {
        "total": 0,
        "recent_categories": [],
        "resolved": 0,
        "escalated": 0,
    }


def test_send_notification_persists_in_app_notification(make_user):
    from models import Notification

    student = make_user("student")

    result = send_notification.invoke({"user_id": student.id, "message": "Your complaint was received."})

    assert result["in_app"] is True
    assert result["email"] is False  # SMTP is unconfigured in tests
    stored = Notification.query.filter_by(user_id=student.id).all()
    assert [row.message for row in stored] == ["Your complaint was received."]


def test_send_notification_without_user_is_a_noop(app_ctx):
    assert send_notification.invoke({"user_id": 0, "message": "ignored"}) == {
        "in_app": False,
        "email": False,
    }

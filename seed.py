"""Seed the helpdesk database with demo users, complaints and agent history.

Usage:
    python seed.py            # seed only if the demo admin is missing
    python seed.py --reset    # wipe all rows first, then seed

Creates: 1 admin, 2 staff per department (12), 3 students and ~30 complaints
with realistic triage metadata, agent traces, AgentRun rows, notifications and
feedback — so the dashboards, charts and Agent Trace panel have data on first
run.
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta

from werkzeug.security import generate_password_hash

from app import create_app
from extensions import db
from models import CATEGORIES, AgentRun, Complaint, Feedback, Notification, User
from schema import ensure_schema

ADMIN = {"username": "admin", "password": "admin123", "role": "admin"}
STAFF_PASSWORD = "staff123"
STUDENT_PASSWORD = "student123"

STUDENTS = [
    {"username": "alice", "email": "alice@college.edu"},
    {"username": "bob", "email": "bob@college.edu"},
    {"username": "carol", "email": "carol@college.edu"},
]

# (text, category, priority, status, sensitive, mode, rating)
COMPLAINTS: list[dict] = [
    ("My semester fee payment was deducted twice from my bank account but the portal still shows it as pending. Please refund the extra amount urgently.",
     "Finance", "High", "resolved", False, "llm", 5),
    ("I have not received the scholarship disbursement for this semester even though my documents were verified last month.",
     "Finance", "Medium", "in_progress", False, "llm", None),
    ("The fee receipt for the exam registration is not downloadable from the student portal. I need it for my visa application.",
     "Finance", "Medium", "resolved", False, "llm", 4),
    ("My tuition fee refund for the dropped elective has not been credited after three weeks.",
     "Finance", "High", "assigned", False, "fallback", None),
    ("I need a fee structure breakdown for the new academic year for my education loan application.",
     "Finance", "Low", "resolved", False, "llm", 3),
    ("My internal marks for Data Structures are missing in the portal although I attended all the exams.",
     "Academic Support", "High", "in_progress", False, "llm", None),
    ("I was not allowed to write the mid-semester exam because my attendance was marked wrong. Please correct it soon.",
     "Academic Support", "High", "resolved", False, "llm", 4),
    ("My elective course allotment shows a subject I never selected. Please help me change it.",
     "Academic Support", "Medium", "assigned", False, "llm", None),
    ("I need my transfer certificate and course completion letter from the academic office.",
     "Academic Support", "Low", "resolved", False, "llm", 5),
    ("The re-evaluation result for my Operating Systems paper has not been published and the deadline is approaching.",
     "Academic Support", "Medium", "submitted", False, "fallback", None),
    ("The campus wifi keeps disconnecting in the library reading room and I cannot access the e-resources.",
     "Technical Support", "Medium", "resolved", False, "llm", 4),
    ("I am unable to log in to the student portal — it says invalid credentials even after resetting twice.",
     "Technical Support", "High", "in_progress", False, "llm", None),
    ("The online exam proctoring software crashed in the middle of my test and my answers were not saved.",
     "Technical Support", "High", "assigned", False, "llm", None),
    ("My registered email id is wrong in the portal so I am not receiving any official circulars.",
     "Technical Support", "Low", "resolved", False, "fallback", 3),
    ("The computer lab printers on the second floor are not working since Monday.",
     "Technical Support", "Low", "resolved", False, "llm", 4),
    ("The water purifier on the second floor of the hostel has been broken for a week.",
     "Hostel Management", "Medium", "in_progress", False, "llm", None),
    ("My hostel room has a leaking ceiling and the electrical socket sparks when it rains.",
     "Hostel Management", "High", "resolved", False, "llm", 5),
    ("The hostel mess food quality has dropped badly and students have fallen ill twice this month.",
     "Hostel Management", "High", "assigned", False, "llm", None),
    ("I want to change my hostel room to a lower floor due to a medical condition. I have a doctor's certificate.",
     "Hostel Management", "Medium", "resolved", False, "llm", 4),
    ("The hostel gate is not locked at night and outsiders are entering the girls' block freely.",
     "Hostel Management", "High", "assigned", False, "llm", None),
    ("A group of senior students is ragging and threatening me in the hostel corridor every night. Please help me.",
     "Hostel Management", "High", "ai_review", True, "llm", None),
    ("My roommate is harassing me and using abusive language. I am scared to stay in the room.",
     "Hostel Management", "High", "ai_review", True, "fallback", None),
    ("I am feeling extremely depressed and hopeless because of the constant pressure. I do not know whom to talk to.",
     "General", "High", "ai_review", True, "llm", None),
    ("The library is not issuing books for the new semester even after showing a valid ID card.",
     "Library", "Medium", "resolved", False, "llm", 4),
    ("The library closes way before the announced timing during exam weeks, which affects our preparation.",
     "Library", "Low", "in_progress", False, "llm", None),
    ("I returned a book three days late and was charged a fine that seems wrong. Please review it.",
     "Library", "Low", "resolved", False, "fallback", 3),
    ("The reading room air conditioning has not been working for a month and it is impossible to study there.",
     "Library", "Medium", "assigned", False, "llm", None),
    ("I lost my library card and need a duplicate one before the exams begin.",
     "Library", "Low", "resolved", False, "llm", 5),
    ("The administration office has not issued my bonafide certificate even after two weeks of applying.",
     "General", "Medium", "in_progress", False, "llm", None),
    ("There is a stray dog menace near the main gate and it is unsafe for students walking in the evening.",
     "General", "Medium", "assigned", False, "llm", None),
    ("My bus pass concession form has been pending at the administration counter for ten days.",
     "General", "Low", "resolved", False, "fallback", 4),
]

SENSITIVE_TERMS = {
    "ragging": ["ragging"],
    "harassing": ["harassment", "abuse"],
    "depressed": ["mental_health"],
}


def _iso(when: datetime) -> str:
    return when.isoformat(timespec="seconds")


def _build_trace(
    text: str,
    category: str,
    priority: str,
    mode: str,
    needs_human: bool,
    staff_username: str | None,
    confidence: float,
    when: datetime,
    rng: random.Random,
) -> list[dict]:
    """Build a realistic Agent Trace for a seeded complaint."""
    lat = lambda: round(rng.uniform(0.004, 0.045), 3)  # noqa: E731
    llm_lat = lambda: round(rng.uniform(0.9, 2.6), 3)  # noqa: E731
    entries = [
        {"step": "input", "agent": "Intake Agent", "status": "ok", "ts": _iso(when),
         "detail": f"Received {len(text)} characters"},
    ]
    if mode == "llm":
        entries += [
            {"step": "tool", "agent": "Triage Agent", "tool": "get_student_history", "status": "ok",
             "latency": lat(), "ts": _iso(when), "detail": "Student history retrieved"},
            {"step": "triage", "agent": "Triage Agent", "status": "ok", "mode": "llm",
             "latency": llm_lat(), "tokens": rng.randint(120, 260), "ts": _iso(when),
             "detail": f"{category} / {priority} (confidence {confidence:.2f})"},
        ]
    else:
        entries += [
            {"step": "tool", "agent": "Triage Agent", "tool": "get_student_history", "status": "ok",
             "latency": lat(), "ts": _iso(when), "detail": "Student history retrieved"},
            {"step": "triage", "agent": "Triage Agent", "status": "fallback", "mode": "fallback",
             "failure_reason": "timeout", "ts": _iso(when),
             "detail": f"LLM unavailable (timeout); keyword rules -> {category} / {priority}"},
        ]

    entries += [
        {"step": "tool", "agent": "Duplicate Check Agent", "tool": "search_similar_complaints",
         "status": "ok", "latency": lat(), "ts": _iso(when),
         "detail": f"{rng.randint(0, 3)} similar case(s); top similarity {rng.uniform(0.1, 0.7):.2f}"},
        {"step": "tool", "agent": "Resolution Agent", "tool": "search_similar_complaints",
         "status": "ok", "latency": lat(), "ts": _iso(when), "detail": "Similar cases retrieved"},
        {"step": "tool", "agent": "Resolution Agent", "tool": "search_policy_kb",
         "status": "ok", "latency": lat(), "ts": _iso(when), "detail": "Policy excerpts retrieved"},
    ]

    if mode == "llm":
        entries.append(
            {"step": "resolution", "agent": "Resolution Agent", "status": "ok", "mode": "llm",
             "latency": llm_lat(), "tokens": rng.randint(180, 420), "ts": _iso(when),
             "detail": "Drafted a grounded reply from policy and similar cases"}
        )
    else:
        entries.append(
            {"step": "resolution", "agent": "Resolution Agent", "status": "fallback", "mode": "fallback",
             "ts": _iso(when), "detail": "Fallback mode: template reply + top policy snippet"}
        )

    if mode == "llm":
        entries.append(
            {"step": "critic", "agent": "Critic Agent", "status": "pass", "mode": "llm",
             "latency": llm_lat(), "tokens": rng.randint(90, 180), "ts": _iso(when),
             "detail": "Verdict: pass. Tone, policy alignment and bias checks cleared."}
        )
    else:
        entries.append(
            {"step": "critic", "agent": "Critic Agent", "status": "skipped", "ts": _iso(when),
             "detail": "Fallback mode: self-review skipped, flagged for human review"}
        )

    entries.append(
        {"step": "supervisor", "agent": "Supervisor Agent", "status": "ok", "ts": _iso(when),
         "detail": "Next action: proceed — moving to the escalation check"}
    )

    if needs_human:
        terms = next((v for k, v in SENSITIVE_TERMS.items() if k in text.lower()), ["sensitive_topic"])
        entries.append(
            {"step": "escalation", "agent": "Escalation Agent", "status": "escalated", "ts": _iso(when),
             "detail": f"Escalated to human review: sensitive topic detected ({', '.join(terms)}). Auto-reply withheld."}
        )
    else:
        entries.append(
            {"step": "escalation", "agent": "Escalation Agent", "status": "ok", "ts": _iso(when),
             "detail": "No escalation required; safe for the standard workflow"}
        )

    entries.append(
        {"step": "tool", "agent": "Routing Agent", "tool": "get_staff_workload", "status": "ok",
         "latency": lat(), "ts": _iso(when), "detail": "Workload computed"}
    )
    if needs_human:
        entries.append(
            {"step": "routing", "agent": "Routing Agent", "status": "escalated", "ts": _iso(when),
             "detail": "Sensitive case: no auto-assignment, placed in the human review queue"}
        )
    elif staff_username:
        entries.append(
            {"step": "routing", "agent": "Routing Agent", "status": "ok", "ts": _iso(when),
             "detail": f"Assigned to {staff_username} — lowest open workload"}
        )
    return entries


def _wipe() -> None:
    """Delete all application rows (children first)."""
    for model in (AgentRun, Notification, Feedback, Complaint, User):
        db.session.query(model).delete()
    db.session.commit()


def seed(reset: bool = False) -> None:
    app = create_app()
    with app.app_context():
        ensure_schema()
        if reset:
            _wipe()

        if User.query.filter_by(username=ADMIN["username"]).first():
            print("Demo data already present — run `python seed.py --reset` to rebuild.")
            return

        rng = random.Random(42)
        now = datetime.now()

        admin = User(
            username=ADMIN["username"],
            password=generate_password_hash(ADMIN["password"]),
            role="admin",
            email="admin@college.edu",
        )
        db.session.add(admin)

        staff_by_department: dict[str, list[User]] = {}
        for department in CATEGORIES:
            staff_by_department[department] = []
            for index in (1, 2):
                member = User(
                    username=f"{department.split()[0].lower()}_staff{index}",
                    password=generate_password_hash(STAFF_PASSWORD),
                    role="staff",
                    department=department,
                    email=f"{department.split()[0].lower()}{index}@college.edu",
                )
                db.session.add(member)
                staff_by_department[department].append(member)

        students = [
            User(
                username=entry["username"],
                password=generate_password_hash(STUDENT_PASSWORD),
                role="student",
                email=entry["email"],
            )
            for entry in STUDENTS
        ]
        db.session.add_all(students)
        db.session.commit()

        student_ids = [student.id for student in students]
        created: list[Complaint] = []

        for offset, item in enumerate(COMPLAINTS):
            text, category, priority, status, sensitive, mode, rating = item
            when = now - timedelta(days=rng.randint(0, 27), hours=rng.randint(0, 23))

            department_staff = staff_by_department[category]
            assigned = None if sensitive else rng.choice(department_staff)
            confidence = round(rng.uniform(0.72, 0.96), 2) if mode == "llm" else 0.5
            resolved = status == "resolved"

            complaint = Complaint(
                student_id=rng.choice(student_ids),
                content=text,
                category=category,
                department=category,
                priority=priority,
                status=status,
                staff_id=assigned.id if assigned else None,
                confidence=confidence,
                sentiment="negative" if priority == "High" else rng.choice(["neutral", "negative"]),
                ai_reasoning=(
                    f"Routed to {category} based on the described issue and its impact on the student."
                    if mode == "llm"
                    else "Fallback rules used"
                ),
                draft_reply=(
                    ""
                    if sensitive
                    else f"Dear student, thank you for reporting this {category.lower()} issue. "
                    f"We have noted your concern about the matter below and our team is actioning it "
                    f"with {priority.lower()} priority. You will receive an update shortly."
                ),
                needs_human=sensitive,
                human_approved=resolved,
                needs_review=mode == "fallback" and not sensitive,
                mode=mode,
                created_at=when,
                updated_at=when + timedelta(hours=rng.randint(1, 40)),
                resolved_at=(when + timedelta(hours=rng.randint(6, 72))) if resolved else None,
            )
            if resolved:
                complaint.response = (
                    f"Your {category.lower()} concern has been resolved by the {category} desk. "
                    "Please let us know if you need anything else."
                )
            complaint.agent_trace = _build_trace(
                text, category, priority, mode, sensitive,
                assigned.username if assigned else None, confidence, when, rng,
            )
            db.session.add(complaint)
            created.append(complaint)

        db.session.commit()

        # AgentRun rows (drive the admin KPIs and the agent performance table).
        for complaint in created:
            latency = round(rng.uniform(1.0, 4.5), 3) if complaint.mode == "llm" else round(rng.uniform(0.3, 1.6), 3)
            db.session.add(
                AgentRun(
                    run_id=f"seed-{complaint.id:04d}",
                    complaint_id=complaint.id,
                    mode=complaint.mode,
                    failure_reason=None if complaint.mode == "llm" else "timeout",
                    steps=len(complaint.agent_trace or []),
                    latency=latency,
                    tokens=sum(int(e.get("tokens", 0) or 0) for e in complaint.agent_trace or []),
                    retries=1 if complaint.mode == "llm" and rng.random() < 0.25 else 0,
                    status="ok" if complaint.mode == "llm" else "degraded",
                    trace=complaint.agent_trace,
                    created_at=complaint.created_at,
                )
            )

        # Feedback on most resolved complaints (drives the rating chart + memory).
        for complaint in created:
            if complaint.status != "resolved":
                continue
            stars = next((i[6] for i in COMPLAINTS if i[0] == complaint.content), None)
            if stars is None:
                continue
            db.session.add(
                Feedback(
                    complaint_id=complaint.id,
                    student_id=complaint.student_id,
                    rating=stars,
                    comments="Thank you for the quick support."
                    if stars >= 4
                    else "The issue took longer than expected.",
                    created_at=complaint.resolved_at or complaint.updated_at,
                )
            )

        # Notifications for the students who filed them.
        for complaint in created:
            if complaint.needs_human:
                message = (
                    f"Your complaint #{complaint.id} has been escalated to a human reviewer "
                    "for careful, confidential handling."
                )
            else:
                message = (
                    f"Your complaint #{complaint.id} was classified as {complaint.category} "
                    f"with {complaint.priority} priority."
                )
            db.session.add(
                Notification(
                    user_id=complaint.student_id,
                    complaint_id=complaint.id,
                    message=message,
                    type="info" if not complaint.needs_human else "review",
                    is_read=rng.random() < 0.4,
                    created_at=complaint.created_at,
                )
            )

        db.session.commit()

        print("Seed complete.")
        print(f"  admin    : {ADMIN['username']} / {ADMIN['password']}")
        print(f"  staff    : e.g. finance_staff1 / {STAFF_PASSWORD}  (2 per department)")
        print(f"  students : alice, bob, carol / {STUDENT_PASSWORD}")
        print(f"  complaints: {len(created)}   agent runs: {AgentRun.query.count()}")


if __name__ == "__main__":
    seed(reset="--reset" in sys.argv)

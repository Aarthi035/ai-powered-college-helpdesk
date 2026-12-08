"""SQLAlchemy models for the Smart College Helpdesk.

The original ``User``, ``Complaint`` and ``Feedback`` models are preserved and
extended with agentic-AI fields (triage metadata, draft replies, escalation
flags, agent trace) plus two new tables: ``Notification`` and ``AgentRun``.
"""
from __future__ import annotations

from datetime import datetime

from flask_login import UserMixin

from extensions import db

# Canonical departments / categories shared by the agents, routing and the UI.
CATEGORIES = [
    "Finance",
    "Academic Support",
    "Technical Support",
    "Hostel Management",
    "Library",
    "General",
]

# Ordered status flow rendered by the student-facing stepper.
STATUS_FLOW = ["submitted", "ai_review", "assigned", "in_progress", "resolved"]

# Human-readable labels for the status stepper / badges.
STATUS_LABELS = {
    "submitted": "Submitted",
    "ai_review": "AI Review",
    "assigned": "Assigned",
    "in_progress": "In Progress",
    "resolved": "Resolved",
}

PRIORITIES = ["High", "Medium", "Low"]


class User(UserMixin, db.Model):
    """A student, staff member or admin."""

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    email = db.Column(db.String(120), nullable=True)
    role = db.Column(db.String(20), nullable=False)  # student / staff / admin
    department = db.Column(db.String(50), nullable=True)

    @property
    def is_student(self) -> bool:
        return self.role == "student"

    @property
    def is_staff(self) -> bool:
        return self.role == "staff"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def initials(self) -> str:
        """Two-letter avatar initials."""
        return (self.username or "?")[:2].upper()


class Complaint(db.Model):
    """A student complaint, enriched with agent triage/resolution metadata."""

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    content = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50))
    priority = db.Column(db.String(10))
    department = db.Column(db.String(50))
    status = db.Column(db.String(20), default="submitted")
    response = db.Column(db.Text)
    staff_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.now)
    updated_at = db.Column(db.DateTime, default=datetime.now)
    resolved_at = db.Column(db.DateTime)

    # --- Agentic-AI fields ---
    confidence = db.Column(db.Float, default=0.0)
    sentiment = db.Column(db.String(20))
    ai_reasoning = db.Column(db.Text)
    draft_reply = db.Column(db.Text)
    needs_human = db.Column(db.Boolean, default=False)
    human_approved = db.Column(db.Boolean, default=False)
    needs_review = db.Column(db.Boolean, default=False)
    mode = db.Column(db.String(10), default="llm")  # llm / fallback
    agent_trace = db.Column(db.JSON, default=list)

    feedback = db.relationship("Feedback", backref="complaint", uselist=False)
    notifications = db.relationship("Notification", backref="complaint", lazy="dynamic")
    agent_runs = db.relationship("AgentRun", backref="complaint", lazy="dynamic")
    student = db.relationship("User", foreign_keys=[student_id])
    staff = db.relationship("User", foreign_keys=[staff_id])

    @property
    def status_index(self) -> int:
        """Zero-based position of the status inside ``STATUS_FLOW``."""
        try:
            return STATUS_FLOW.index(self.status or "submitted")
        except ValueError:
            return 0

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status or "submitted", self.status)


class Feedback(db.Model):
    """Student satisfaction rating for a resolved complaint."""

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"))
    student_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    rating = db.Column(db.Integer)
    comments = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.now)


class Notification(db.Model):
    """In-app notification (optionally mirrored to email)."""

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=True)
    message = db.Column(db.Text, nullable=False)
    type = db.Column(db.String(30), default="info")
    is_read = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.now)


class AgentRun(db.Model):
    """One execution of the agent graph, used for tracing and monitoring."""

    id = db.Column(db.Integer, primary_key=True)
    run_id = db.Column(db.String(64), unique=True, nullable=False)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=True)
    mode = db.Column(db.String(10), default="llm")  # llm / fallback
    failure_reason = db.Column(db.String(200))
    steps = db.Column(db.Integer, default=0)
    latency = db.Column(db.Float, default=0.0)
    tokens = db.Column(db.Integer, default=0)
    retries = db.Column(db.Integer, default=0)
    status = db.Column(db.String(20), default="ok")  # ok / degraded / error
    trace = db.Column(db.JSON, default=list)
    created_at = db.Column(db.DateTime, default=datetime.now)

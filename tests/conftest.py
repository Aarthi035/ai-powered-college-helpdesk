"""Shared pytest fixtures.

Environment variables are set **before** any project module is imported because
``config.Config`` reads them at class-definition time. Tests therefore always run
against a throwaway SQLite database, inline (``AGENT_ASYNC=0``) and with the LLM
disabled unless a test explicitly enables it.
"""
from __future__ import annotations

import itertools
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TMP_DIR = Path(tempfile.mkdtemp(prefix="helpdesk-tests-"))

os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP_DIR / 'test.db').as_posix()}"
os.environ["AGENT_CHECKPOINT_DB"] = str(_TMP_DIR / "checkpoints.sqlite")
os.environ["AGENT_ASYNC"] = "0"
os.environ["RATELIMIT_STORAGE_URI"] = "memory://"
# An empty (but present) value wins over anything in a developer's .env, so the
# suite never reaches the network by accident.
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_API_KEY"] = ""

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def flask_app():
    """The Flask application built against the throwaway database."""
    from app import app

    app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
    return app


@pytest.fixture
def app_ctx(flask_app):
    """Push an app context and start every test from empty tables."""
    from extensions import db
    from models import AgentRun, Complaint, Feedback, Notification, User

    with flask_app.app_context():
        for model in (AgentRun, Notification, Feedback, Complaint, User):
            db.session.query(model).delete()
        db.session.commit()
        try:
            yield flask_app
        finally:
            db.session.remove()


@pytest.fixture
def make_user(app_ctx):
    """Factory creating a persisted user."""
    from werkzeug.security import generate_password_hash

    from extensions import db
    from models import User

    counter = itertools.count(1)

    def factory(role: str = "student", department: str | None = None, username: str | None = None):
        user = User(
            username=username or f"{role}{next(counter)}",
            password=generate_password_hash("secret"),
            role=role,
            department=department,
        )
        db.session.add(user)
        db.session.commit()
        return user

    return factory


@pytest.fixture
def make_complaint(app_ctx):
    """Factory creating a persisted complaint."""
    from extensions import db
    from models import Complaint

    def factory(content: str, student_id: int | None = None, **fields):
        complaint = Complaint(
            student_id=student_id,
            content=content,
            status=fields.pop("status", "submitted"),
            **fields,
        )
        db.session.add(complaint)
        db.session.commit()
        return complaint

    return factory

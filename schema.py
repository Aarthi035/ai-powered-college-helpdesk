"""Safe, additive database migration.

``db.create_all`` creates new tables but will not add columns to tables that
already exist (the shipped ``instance/helpdesk.db`` already has ``user``,
``complaint`` and ``feedback``). This module adds any missing columns with
``ALTER TABLE ... ADD COLUMN`` after inspecting the live schema, so the existing
database keeps working without a full reset.
"""
from __future__ import annotations

from sqlalchemy import inspect, text

from extensions import db

# Columns added to pre-existing tables: {table: {column: "SQL type"}}.
_ADDITIVE_COLUMNS: dict[str, dict[str, str]] = {
    "user": {
        "email": "VARCHAR(120)",
    },
    "complaint": {
        "resolved_at": "DATETIME",
        "confidence": "FLOAT DEFAULT 0",
        "sentiment": "VARCHAR(20)",
        "ai_reasoning": "TEXT",
        "draft_reply": "TEXT",
        "needs_human": "BOOLEAN DEFAULT 0",
        "human_approved": "BOOLEAN DEFAULT 0",
        "needs_review": "BOOLEAN DEFAULT 0",
        "mode": "VARCHAR(10) DEFAULT 'llm'",
        "agent_trace": "JSON",
    },
    "feedback": {
        "created_at": "DATETIME",
    },
}


def _existing_columns(table: str) -> set[str]:
    """Column names present in ``table`` (works on SQLite and Postgres)."""
    return {column["name"] for column in inspect(db.engine).get_columns(table)}


def ensure_schema() -> list[str]:
    """Create missing tables and add missing columns.

    Returns the list of ``table.column`` names that were added, which is handy
    for logging during startup.
    """
    db.create_all()
    inspector = inspect(db.engine)
    added: list[str] = []

    for table, columns in _ADDITIVE_COLUMNS.items():
        if not inspector.has_table(table):
            continue
        present = _existing_columns(table)
        for column, sql_type in columns.items():
            if column in present:
                continue
            db.session.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
            added.append(f"{table}.{column}")

    if added:
        db.session.commit()
    return added

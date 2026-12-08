"""Assemble and run the LangGraph agent state machine.

``get_graph`` compiles the graph once per process. A SQLite checkpointer gives
each complaint its own short-term memory thread (per ``complaint_id``); if the
SQLite checkpointer is unavailable the graph falls back to in-memory checkpoints.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from agents import nodes
from agents.state import AgentState
from agents.tracing import new_run_id, record_agent_run
from config import Config

NODE_NAMES = [
    "intake",
    "triage",
    "resolution",
    "duplicate_check",
    "critic",
    "supervisor",
    "escalation",
    "routing",
]

_compiled: Any = None
_checkpointer_name = "none"


def _build_checkpointer() -> tuple[Any, str]:
    """Create a SQLite checkpointer, falling back to in-memory storage."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = Path(Config.AGENT_CHECKPOINT_DB)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver, "sqlite"
    except Exception:
        try:
            from langgraph.checkpoint.memory import MemorySaver

            return MemorySaver(), "memory"
        except Exception:  # pragma: no cover - only on a broken install
            return None, "none"


def _route_after_supervisor(state: AgentState) -> str:
    """Conditional edge implementing the critic/supervisor retry loop."""
    return "resolution" if state.get("next_action") == "retry" else "escalation"


def build_graph(checkpointer: Any = None) -> Any:
    """Build and compile the agent graph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", nodes.intake_node)
    builder.add_node("triage", nodes.triage_node)
    builder.add_node("resolution", nodes.resolution_node)
    builder.add_node("duplicate_check", nodes.duplicate_check_node)
    builder.add_node("critic", nodes.critic_node)
    builder.add_node("supervisor", nodes.supervisor_node)
    builder.add_node("escalation", nodes.escalation_node)
    builder.add_node("routing", nodes.routing_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "triage")

    # Fan out: resolution and duplicate detection run in parallel.
    builder.add_edge("triage", "resolution")
    builder.add_edge("triage", "duplicate_check")
    builder.add_edge("resolution", "critic")
    builder.add_edge("duplicate_check", "critic")

    builder.add_edge("critic", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {"resolution": "resolution", "escalation": "escalation"},
    )
    builder.add_edge("escalation", "routing")
    builder.add_edge("routing", END)

    return builder.compile(checkpointer=checkpointer)


def get_graph() -> Any:
    """Return the process-wide compiled graph."""
    global _compiled, _checkpointer_name
    if _compiled is None:
        checkpointer, _checkpointer_name = _build_checkpointer()
        _compiled = build_graph(checkpointer)
    return _compiled


def reset_graph() -> None:
    """Drop the compiled graph (used by tests)."""
    global _compiled, _checkpointer_name
    _compiled = None
    _checkpointer_name = "none"


def graph_info() -> dict[str, Any]:
    """Diagnostics describing the compiled graph."""
    return {
        "nodes": NODE_NAMES,
        "checkpointer": _checkpointer_name,
        "compiled": _compiled is not None,
    }


def run_agent(
    complaint_text: str,
    *,
    student_id: Optional[int] = None,
    complaint_id: Optional[int] = None,
    thread_id: Optional[str] = None,
    record: bool = True,
) -> dict[str, Any]:
    """Execute the full agent pipeline for one complaint.

    The complaint row is expected to exist already (saved by the caller), so a
    graph failure can never lose the student's submission.
    """
    graph = get_graph()
    started = time.perf_counter()
    run_id = new_run_id()

    initial: dict[str, Any] = {
        "complaint_text": complaint_text,
        "student_id": student_id,
        "complaint_id": complaint_id,
        "trace": [],
    }
    config = None
    if _checkpointer_name != "none":
        # One checkpoint thread per analysis run, namespaced by complaint. A
        # fresh thread per run keeps the trace clean when a complaint is
        # re-analysed (LangGraph re-executes from START on a reused thread).
        thread = thread_id or f"complaint-{complaint_id or 'new'}-{run_id}"
        config = {"configurable": {"thread_id": thread}}

    final = graph.invoke(initial, config) if config else graph.invoke(initial)
    latency = time.perf_counter() - started

    trace = list(final.get("trace", []))
    tokens = sum(int(entry.get("tokens", 0) or 0) for entry in trace)
    iterations = int(final.get("iterations", 0) or 0)
    retries = max(0, iterations - 1)
    mode = final.get("mode", "llm")

    final.update(
        {
            "run_id": run_id,
            "latency": round(latency, 3),
            "tokens": tokens,
            "retries": retries,
            "mode": mode,
        }
    )

    if record:
        record_agent_run(
            run_id=run_id,
            complaint_id=complaint_id,
            trace=trace,
            mode=mode,
            status="ok" if mode == "llm" else "degraded",
            failure_reason=final.get("failure_reason"),
            latency=latency,
            tokens=tokens,
            retries=retries,
        )
    return final

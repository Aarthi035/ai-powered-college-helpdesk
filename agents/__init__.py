"""Agentic AI layer for the Smart College Helpdesk.

Public entry point is :func:`agents.graph.build_graph`, which assembles the
LangGraph state machine used by the Flask app and the evaluation harness.
"""
from agents.state import AgentState

__all__ = ["AgentState"]

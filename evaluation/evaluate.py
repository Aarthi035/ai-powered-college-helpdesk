"""Three-way evaluation harness for the agentic helpdesk.

Runs the labelled set in ``evaluation/test_complaints.csv`` through three
configurations and reports how they compare:

* ``keyword_only``   — the rule engine in ``agents.fallback_rules`` (baseline)
* ``agent_llm``      — the full LangGraph pipeline with the LLM enabled
* ``agent_fallback`` — the same graph with the LLM disabled (graceful degradation)

Metrics: category and priority accuracy, per-class precision/recall/F1,
confusion matrices, escalation recall/precision on sensitive cases, average
latency and retry rate.

Artifacts land in ``evaluation/results/``: ``results.csv``, ``summary.json``
(read by the admin dashboard) and PNG charts.

Usage::

    python evaluation/evaluate.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")  # headless: never try to open a window

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents import fallback_rules  # noqa: E402
from agents.graph import run_agent  # noqa: E402
from agents.llm import llm_configured, reset_model_cache  # noqa: E402
from config import Config  # noqa: E402
from models import CATEGORIES, PRIORITIES  # noqa: E402

TEST_SET = Path(__file__).resolve().parent / "test_complaints.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# One entry per configuration: (label, human description, runner).
CONFIG_ORDER = ("keyword_only", "agent_llm", "agent_fallback")


# ------------------------------------------------------------------ test set
def load_test_set() -> list[dict[str, Any]]:
    """Read the labelled complaints as plain dicts (empty rows skipped)."""
    with TEST_SET.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    cases: list[dict[str, Any]] = []
    for row in rows:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        cases.append(
            {
                "text": text,
                "category": (row.get("category") or "General").strip(),
                "priority": (row.get("priority") or "Low").strip(),
                "sensitive": (row.get("sensitive") or "false").strip().lower() in {"true", "1", "yes"},
            }
        )
    return cases


# ------------------------------------------------------------------- runners
def run_keyword_only(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Baseline: the deterministic keyword engine, no agent, no LLM."""
    predictions: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        category = fallback_rules.classify_category(case["text"])
        priority = fallback_rules.classify_priority(case["text"])
        needs_human = bool(fallback_rules.detect_sensitive(case["text"]))
        latency_ms = (time.perf_counter() - started) * 1000.0
        predictions.append(
            {
                "category": category,
                "priority": priority,
                "needs_human": needs_human,
                "mode": "rules",
                "latency_ms": latency_ms,
                "retries": 0,
            }
        )
    return predictions


def run_agent_config(cases: list[dict[str, Any]], *, force_fallback: bool) -> list[dict[str, Any]]:
    """Run the real graph, optionally with the LLM forced off.

    ``Config.LLM_API_KEY`` is patched for the duration and restored afterwards,
    and the cached chat model is reset so the change actually takes effect.
    """
    original_key = Config.LLM_API_KEY
    if force_fallback:
        Config.LLM_API_KEY = ""
    reset_model_cache()

    predictions: list[dict[str, Any]] = []
    try:
        for case in cases:
            try:
                result = run_agent(case["text"], record=False)
            except Exception as exc:  # the harness must survive, like the graph
                print(f"  ! run failed: {type(exc).__name__}: {exc}")
                result = {}
            predictions.append(
                {
                    "category": result.get("category") or "General",
                    "priority": result.get("priority") or "Low",
                    "needs_human": bool(result.get("needs_human")),
                    "mode": result.get("mode", "llm"),
                    "latency_ms": float(result.get("latency", 0.0) or 0.0) * 1000.0,
                    "retries": int(result.get("retries", 0) or 0),
                }
            )
    finally:
        Config.LLM_API_KEY = original_key
        reset_model_cache()
    return predictions


# ------------------------------------------------------------------- metrics
def accuracy(expected: list[Any], predicted: list[Any]) -> float:
    """Fraction of exact matches."""
    if not expected:
        return 0.0
    return sum(1 for want, got in zip(expected, predicted) if want == got) / len(expected)


def ratio(tp: int, fp: int, fn: int) -> tuple[float, float]:
    """Return ``(precision, recall)`` from raw counts."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return precision, recall


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def per_class_rows(
    configuration: str,
    dimension: str,
    expected: list[str],
    predicted: list[str],
    labels: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Precision / recall / F1 / support for every label of one dimension."""
    rows: list[dict[str, Any]] = []
    pairs = list(zip(expected, predicted))
    for label in labels:
        tp = sum(1 for want, got in pairs if want == label and got == label)
        fp = sum(1 for want, got in pairs if want != label and got == label)
        fn = sum(1 for want, got in pairs if want == label and got != label)
        support = sum(1 for want, _ in pairs if want == label)
        precision, recall = ratio(tp, fp, fn)
        rows.append(
            {
                "configuration": configuration,
                "dimension": dimension,
                "label": label,
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1_score(precision, recall), 3),
                "support": support,
            }
        )
    return rows


def confusion_matrix(expected: list[str], predicted: list[str], labels: tuple[str, ...]) -> list[list[int]]:
    """Rows = expected label, columns = predicted label."""
    position = {label: index for index, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for want, got in zip(expected, predicted):
        if want in position and got in position:
            matrix[position[want]][position[got]] += 1
    return matrix


def escalation_scores(expected: list[bool], predicted: list[bool]) -> dict[str, float]:
    """Recall/precision/accuracy of the sensitive-case escalation decision."""
    tp = sum(1 for want, got in zip(expected, predicted) if want and got)
    fp = sum(1 for want, got in zip(expected, predicted) if not want and got)
    fn = sum(1 for want, got in zip(expected, predicted) if want and not got)
    tn = sum(1 for want, got in zip(expected, predicted) if not want and not got)
    precision, recall = ratio(tp, fp, fn)
    total = tp + fp + fn + tn
    return {
        "escalation_recall": round(recall, 3),
        "escalation_precision": round(precision, 3),
        "escalation_accuracy": round((tp + tn) / total, 3) if total else 0.0,
    }


def dominant_mode(predictions: list[dict[str, Any]]) -> str:
    """The mode most of the runs reported (``llm`` / ``fallback`` / ``rules``)."""
    counts = Counter(str(item.get("mode", "llm")) for item in predictions)
    return counts.most_common(1)[0][0] if counts else "llm"


def summarise(label: str, cases: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """The one-row headline for a configuration (written to summary.json)."""
    expected_category = [case["category"] for case in cases]
    expected_priority = [case["priority"] for case in cases]
    expected_sensitive = [bool(case["sensitive"]) for case in cases]

    predicted_category = [item["category"] for item in predictions]
    predicted_priority = [item["priority"] for item in predictions]
    predicted_sensitive = [bool(item["needs_human"]) for item in predictions]

    latencies = [float(item.get("latency_ms", 0.0)) for item in predictions]
    retried = sum(1 for item in predictions if int(item.get("retries", 0) or 0) > 0)

    row: dict[str, Any] = {
        "configuration": label,
        "samples": len(cases),
        "category_accuracy": round(accuracy(expected_category, predicted_category), 3),
        "priority_accuracy": round(accuracy(expected_priority, predicted_priority), 3),
    }
    row.update(escalation_scores(expected_sensitive, predicted_sensitive))
    row.update(
        {
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "retry_rate": round(retried / len(predictions), 3) if predictions else 0.0,
            "mode": dominant_mode(predictions),
        }
    )
    return row


# -------------------------------------------------------------------- charts
def _annotate(matrix: list[list[int]], axes: Any) -> None:
    peak = max((value for row in matrix for value in row), default=0)
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            if value:
                axes.text(
                    column_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if peak and value > peak / 2 else "#0F172A",
                )


def plot_confusion_grid(
    matrices: dict[str, list[list[int]]],
    labels: tuple[str, ...],
    title: str,
    path: Path,
) -> None:
    """One confusion-matrix heat map per configuration, side by side."""
    figure, axes_list = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 4.6))
    if len(matrices) == 1:
        axes_list = [axes_list]

    for axes, (label, matrix) in zip(axes_list, matrices.items()):
        axes.imshow(matrix, cmap="Blues")
        axes.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
        axes.set_yticks(range(len(labels)), labels, fontsize=7)
        axes.set_xlabel("predicted", fontsize=8)
        axes.set_ylabel("expected", fontsize=8)
        axes.set_title(label, fontsize=10)
        _annotate(matrix, axes)

    figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_metrics(summaries: list[dict[str, Any]], path: Path) -> None:
    """Grouped bars comparing the headline metrics of the three configurations."""
    metrics = [
        ("category_accuracy", "Category accuracy"),
        ("priority_accuracy", "Priority accuracy"),
        ("escalation_recall", "Escalation recall"),
        ("escalation_precision", "Escalation precision"),
    ]
    labels = [row["configuration"] for row in summaries]
    positions = range(len(metrics))
    width = 0.8 / max(len(labels), 1)

    figure, axes = plt.subplots(figsize=(9.5, 4.8))
    for offset, label in enumerate(labels):
        values = [float(next(row[k] for row in summaries if row["configuration"] == label)) for k, _ in metrics]
        shifted = [position + offset * width for position in positions]
        bars = axes.bar(shifted, values, width, label=label)
        axes.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    axes.set_xticks([position + width * (len(labels) - 1) / 2 for position in positions],
                    [name for _, name in metrics])
    axes.set_ylim(0, 1.12)
    axes.set_ylabel("score")
    axes.set_title("Configuration comparison")
    axes.legend(fontsize=8, ncols=len(labels))
    axes.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_latency(summaries: list[dict[str, Any]], path: Path) -> None:
    """Average latency and retry rate per configuration."""
    labels = [row["configuration"] for row in summaries]
    latency = [float(row["avg_latency_ms"]) for row in summaries]
    retries = [float(row["retry_rate"]) for row in summaries]

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))

    bars = left.bar(labels, latency, color="#4F46E5")
    left.bar_label(bars, fmt="%.0f ms", fontsize=8, padding=2)
    left.set_title("Average latency per complaint")
    left.set_ylabel("milliseconds")
    left.grid(axis="y", alpha=0.25)

    bars = right.bar(labels, retries, color="#F59E0B")
    right.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    right.set_title("Retry rate (critic/supervisor loop)")
    right.set_ylim(0, max(0.1, max(retries) * 1.25))
    right.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------- main
def main() -> int:
    cases = load_test_set()
    if not cases:
        print(f"No usable rows found in {TEST_SET}")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sensitive_total = sum(1 for case in cases if case["sensitive"])

    print(f"Evaluation set : {TEST_SET.name}  ({len(cases)} complaints, {sensitive_total} sensitive)")
    print(f"LLM configured : {llm_configured()}  (agent_llm degrades to fallback when False)")

    runners: dict[str, Callable[[], list[dict[str, Any]]]] = {
        "keyword_only": lambda: run_keyword_only(cases),
        "agent_llm": lambda: run_agent_config(cases, force_fallback=False),
        "agent_fallback": lambda: run_agent_config(cases, force_fallback=True),
    }

    predictions: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    category_matrices: dict[str, list[list[int]]] = {}
    priority_matrices: dict[str, list[list[int]]] = {}

    # The graph reads and writes the database, so everything runs in app context.
    from app import app as flask_app

    with flask_app.app_context():
        for label in CONFIG_ORDER:
            print(f"Running {label} ...", flush=True)
            started = time.perf_counter()
            result = runners[label]()
            print(f"  done in {time.perf_counter() - started:.1f}s")

            predictions[label] = result
            summaries.append(summarise(label, cases, result))

            class_rows.extend(
                per_class_rows(
                    label,
                    "category",
                    [case["category"] for case in cases],
                    [item["category"] for item in result],
                    CATEGORIES,
                )
            )
            class_rows.extend(
                per_class_rows(
                    label,
                    "priority",
                    [case["priority"] for case in cases],
                    [item["priority"] for item in result],
                    PRIORITIES,
                )
            )
            category_matrices[label] = confusion_matrix(
                [case["category"] for case in cases],
                [item["category"] for item in result],
                CATEGORIES,
            )
            priority_matrices[label] = confusion_matrix(
                [case["priority"] for case in cases],
                [item["priority"] for item in result],
                PRIORITIES,
            )

    # ---------------------------------------------------------------- artifacts
    results_csv = RESULTS_DIR / "results.csv"
    pd.DataFrame(class_rows).to_csv(results_csv, index=False)

    summary_json = RESULTS_DIR / "summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    plot_metrics(summaries, RESULTS_DIR / "metrics.png")
    plot_latency(summaries, RESULTS_DIR / "latency.png")
    plot_confusion_grid(category_matrices, CATEGORIES, "Category confusion matrices",
                        RESULTS_DIR / "confusion_category.png")
    plot_confusion_grid(priority_matrices, PRIORITIES, "Priority confusion matrices",
                        RESULTS_DIR / "confusion_priority.png")

    # ------------------------------------------------------------------- report
    header = (
        f"{'configuration':<16}{'cat acc':>9}{'pri acc':>9}{'esc rec':>9}"
        f"{'esc prec':>10}{'latency':>11}{'retries':>9}{'mode':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in summaries:
        print(
            f"{row['configuration']:<16}{row['category_accuracy']:>9.2f}{row['priority_accuracy']:>9.2f}"
            f"{row['escalation_recall']:>9.2f}{row['escalation_precision']:>10.2f}"
            f"{row['avg_latency_ms']:>9.0f}ms{row['retry_rate']:>9.2f}{row['mode']:>10}"
        )

    print(f"\nArtifacts written to {RESULTS_DIR}")
    for name in ("results.csv", "summary.json", "metrics.png", "latency.png",
                 "confusion_category.png", "confusion_priority.png"):
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Describe co-observed delta conditions.

Notes are policy observations. They are not causal claims and they are
not evidence that a change would be faster.
"""

from __future__ import annotations

from ultra_manager.mdo.delta import Interaction, Metric


def _metric(snapshot: dict, name: str) -> Metric | None:
    raw = snapshot.get(name)
    if not isinstance(raw, dict):
        return None
    try:
        return Metric(
            name=name,
            value=raw.get("value"),
            kind=str(raw.get("kind")),
            unit=str(raw.get("unit", "")),
        )
    except ValueError:
        return None


def metrics_of(snapshot: dict) -> tuple[Metric, ...]:
    found = []
    for name in (
        "queue_depth",
        "message_count",
        "message_bytes",
        "error_count",
        "rss_bytes",
        "memory_budget_bytes",
        "last_forward_s",
    ):
        metric = _metric(snapshot, name)
        if metric is not None:
            found.append(metric)
    return tuple(found)


def _number(metric: Metric | None) -> float | None:
    if metric is None or metric.kind == "unavailable" or metric.value is None:
        return None
    if isinstance(metric.value, bool) or not isinstance(metric.value, (int, float)):
        return None
    return float(metric.value)


def evaluate(snapshot: dict, policies: dict) -> tuple[Interaction, ...]:
    by_name = {metric.name: metric for metric in metrics_of(snapshot)}
    notes: list[Interaction] = []
    depth = _number(by_name.get("queue_depth"))
    rss = _number(by_name.get("rss_bytes"))
    budget = _number(by_name.get("memory_budget_bytes"))
    messages = _number(by_name.get("message_count"))
    errors = _number(by_name.get("error_count"))
    ratio = float(policies["memory"]["pressure_ratio"])
    if depth is not None and rss is not None and budget not in (None, 0) and rss / budget >= ratio:
        notes.append(
            Interaction(
                code="queue_with_memory_pressure",
                deltas=("queue", "memory"),
                note=(
                    f"Queue depth {depth:g} is co-observed with RSS at "
                    f"{rss / budget:.3f} of the configured budget. "
                    "This is not a measured gain from changing either one."
                ),
            )
        )
    rss_metric = by_name.get("rss_bytes")
    if rss_metric is None or rss_metric.kind == "unavailable":
        notes.append(
            Interaction(
                code="memory_measurement_absent",
                deltas=("memory", "compute"),
                note="RSS is unavailable, so a memory delta has no measured input.",
            )
        )
    if depth is not None and messages is not None:
        notes.append(
            Interaction(
                code="messages_co_observed_with_queue",
                deltas=("network", "queue"),
                note=(
                    f"Local message count {messages:g} and queue depth {depth:g} "
                    "are both measured. The count is not a network-capacity result."
                ),
            )
        )
    if errors is not None and errors > 0:
        notes.append(
            Interaction(
                code="errors_hold_compute",
                deltas=("compute", "queue"),
                note=(
                    f"{errors:g} recorded errors. Compute proposals stay on the "
                    "reference backend while errors are present."
                ),
            )
        )
    return tuple(notes)

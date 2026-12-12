"""Build several proposal-only candidates from one metric snapshot.

Nothing in this module starts a kernel or edits a queue limit.
"""

from __future__ import annotations

from ultra_manager.mdo.delta import Delta, Metric, Proposal
from ultra_manager.mdo.evaluator import evaluate, metrics_of


def _value(inputs: tuple[Metric, ...], name: str) -> int | float | None:
    for metric in inputs:
        if metric.name == name and metric.kind != "unavailable" and isinstance(metric.value, (int, float)):
            if isinstance(metric.value, bool):
                return None
            return metric.value
    return None


def _proposal(
    proposal_id: str,
    delta: Delta,
    rationale: str,
    inputs: tuple[Metric, ...],
    interactions,
) -> Proposal:
    text = rationale.rstrip() + " This is a proposal, not a measured improvement."
    return Proposal(
        proposal_id=proposal_id,
        mode="proposal_only",
        deltas=(delta,),
        rationale=text,
        inputs=inputs,
        interactions=interactions,
        claimed_improvement=None,
    )


def generate(snapshot: dict, policies: dict) -> list[Proposal]:
    inputs = metrics_of(snapshot)
    interactions = evaluate(snapshot, policies)
    depth = _value(inputs, "queue_depth")
    high = int(policies["queue"]["high_depth"])
    if depth is not None and depth > high:
        queue = Delta("queue", "cap", high, "tasks")
        queue_why = f"Measured queue depth {depth:g} is above the policy high_depth {high}."
    else:
        queue = Delta("queue", "hold", None, "tasks")
        shown = "unavailable" if depth is None else f"{depth:g}"
        queue_why = f"Queue depth is {shown}. The cap is held."

    rss = _value(inputs, "rss_bytes")
    budget = _value(inputs, "memory_budget_bytes")
    ratio = float(policies["memory"]["pressure_ratio"])
    if rss is None or budget in (None, 0):
        memory = Delta("memory", "hold", None, "bytes")
        memory_why = "RSS or the budget is not a usable number. No memory change is proposed."
    elif rss / budget >= ratio:
        memory = Delta("memory", "reject_growth", int(budget), "bytes")
        memory_why = (
            f"Measured RSS is {rss / budget:.3f} of the configured budget, "
            f"at or above pressure_ratio {ratio}. Growth of the budget is refused."
        )
    else:
        memory = Delta("memory", "hold", None, "bytes")
        memory_why = f"Measured RSS is {rss / budget:.3f} of the configured budget. The budget is held."

    backend = str(policies["compute"]["unmeasured_backend"])
    compute = Delta("compute", "hold", backend, "backend")
    compute_why = (
        f"No backend switch is proposed. Unmeasured kernels stay off the "
        f"execution path; the named backend is {backend}."
    )
    network = Delta("network", "hold", False, "external")
    network_why = "External network stays disabled. Message counts are local-transport totals."
    return [
        _proposal("queue", queue, queue_why, inputs, interactions),
        _proposal("memory", memory, memory_why, inputs, interactions),
        _proposal("compute", compute, compute_why, inputs, interactions),
        _proposal("network", network, network_why, inputs, interactions),
    ]

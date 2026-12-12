"""Acceptance rules.

Speed is not sufficient. A faster sample is held when correctness failed,
the sample count is short, or the timed work does not exercise the change.
"""

from __future__ import annotations

from ultra_manager.oku_runtime.stats import summarize


# Medians below this are dominated by timer resolution on a small mix.
MIN_COMPARABLE_SECONDS = 0.001


def judge(
    sample: dict,
    *,
    min_repeats: int,
    max_regression_ratio: float,
    time_limit_s: float,
) -> dict:
    baseline = [float(value) for value in sample.get("baseline_s", [])]
    candidate = [float(value) for value in sample.get("candidate_s", [])]
    base_stats = summarize(baseline)
    cand_stats = summarize(candidate)
    correct = bool(sample.get("correct"))
    memory_ok = bool(sample.get("within_memory"))
    duration = float(sample.get("duration_s", 0.0))
    within_time = duration <= time_limit_s
    node_state = sample.get("node_state", "READY")
    node_ok = node_state in ("READY", "BUSY")
    repeats = min(len(baseline), len(candidate))
    origin = sample.get("sample_origin", "kernel")
    base_median = base_stats["median"]
    cand_median = cand_stats["median"]
    comparable = base_median is not None and cand_median is not None
    too_short = comparable and base_median < MIN_COMPARABLE_SECONDS
    noisy = False
    if base_stats["coefficient_of_variation"] and base_stats["coefficient_of_variation"]["value"] > 0.5:
        noisy = True
    if cand_stats["coefficient_of_variation"] and cand_stats["coefficient_of_variation"]["value"] > 0.5:
        noisy = True
    regression = False
    improved = False
    if comparable and not too_short and not noisy and base_median > 0:
        regression = (cand_median / base_median) > max_regression_ratio
        improved = cand_median < base_median
    change_measured = bool(sample.get("change_was_measured")) and origin == "kernel"
    reasons: list[str] = []
    if not correct:
        decision = "reject"
        reasons.append("correctness failed")
    elif not memory_ok:
        decision = "reject"
        reasons.append("memory budget exceeded")
    elif not within_time:
        decision = "reject"
        reasons.append("time limit exceeded")
    elif not node_ok:
        decision = "reject"
        reasons.append("node state is not usable")
    elif regression:
        decision = "reject"
        reasons.append("major slowdown")
    elif repeats < min_repeats or not comparable or too_short or noisy:
        decision = "hold"
        reasons.append("not enough stable repeats to compare speed")
    elif not change_measured:
        decision = "hold"
        reasons.append("the timed workload does not measure the proposed setting")
    elif not improved:
        decision = "hold"
        reasons.append("no measured improvement")
    else:
        decision = "accept"
        reasons.append("correctness held and the measured change was faster")
    improvement = None
    if comparable:
        improvement = {
            "value": base_median - cand_median,
            "kind": "derived",
            "unit": "seconds",
            "derivation": "baseline median minus candidate median",
            "note": "descriptive difference; not a significance test",
            "sample_origin": origin,
        }
    return {
        "decision": decision,
        "reasons": reasons,
        "baseline_performance": {**base_stats, "sample_origin": origin},
        "candidate_performance": {**cand_stats, "sample_origin": origin},
        "measured_improvement": improvement,
        "measurement_variance": {
            "baseline_stdev": base_stats["stdev"],
            "candidate_stdev": cand_stats["stdev"],
            "kind": "derived" if base_stats["stdev"] is not None else "unavailable",
            "note": base_stats["note"],
        },
        "repeat_count": repeats,
        "min_repeats": min_repeats,
    }

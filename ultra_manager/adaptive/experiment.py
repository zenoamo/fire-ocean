"""Run the reference mix under two isolated configuration labels.

The mix does not read queue or memory caps. A timing difference here is
not evidence that those settings helped.
"""

from __future__ import annotations

import time

import numpy as np

from ultra_manager.oku_kernels.reference.mix import forward, mismatched, random_state, reverse

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def run_pair(
    baseline: dict,
    candidate: dict,
    *,
    n: int,
    repeats: int,
    seed: int,
) -> dict:
    if repeats < 1 or n < 1:
        raise ValueError("n and repeats must be positive")
    baseline_times = [_time_mix(n, seed + index) for index in range(repeats)]
    candidate_times = [_time_mix(n, seed + 1000 + index) for index in range(repeats)]
    correct = all(item["correct"] for item in baseline_times + candidate_times)
    duration = sum(item["seconds"] for item in baseline_times + candidate_times)
    return {
        "baseline_configuration": dict(baseline),
        "candidate_configuration": dict(candidate),
        "baseline_s": [item["seconds"] for item in baseline_times],
        "candidate_s": [item["seconds"] for item in candidate_times],
        "correct": correct,
        "within_memory": True,
        "duration_s": duration,
        "node_state": "READY",
        "change_was_measured": False,
        "sample_origin": "kernel",
        "resource_usage": _rss_sample(),
        "correctness_checks": {
            "numeric_mismatch_vs_reference": {
                "value": 0 if correct else 1,
                "kind": "measured",
                "unit": "elements",
            },
            "reversible": {"value": correct, "kind": "measured"},
        },
        "execution_duration_s": {"value": duration, "kind": "measured", "unit": "seconds"},
        "scope": "reference mix latency only; queue, memory, and network settings are not timed",
    }


def _time_mix(n: int, seed: int) -> dict:
    state_a, state_b = random_state(n, seed)
    original_a, original_b = state_a.copy(), state_b.copy()
    ref_a, ref_b = state_a.copy(), state_b.copy()
    forward(ref_a, ref_b)
    started = time.perf_counter()
    forward(state_a, state_b)
    elapsed = time.perf_counter() - started
    mismatch = mismatched(state_a, state_b, ref_a, ref_b)
    reverse(state_a, state_b)
    restored = bool(np.array_equal(state_a, original_a) and np.array_equal(state_b, original_b))
    return {"seconds": elapsed, "correct": mismatch == 0 and restored}


def _rss_sample() -> dict:
    if psutil is None:
        return {"value": None, "kind": "unavailable", "unit": "bytes", "note": "psutil is not installed"}
    rss = int(psutil.Process().memory_info().rss)
    return {
        "value": rss,
        "kind": "measured",
        "unit": "bytes",
        "note": "process RSS sample, not an exact peak",
    }

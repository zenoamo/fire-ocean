"""Descriptive timing summaries.

A single observation has a null sample standard deviation. These figures
are not a confidence interval and not a significance test.
"""

from __future__ import annotations

import math


def summarize(values: list[float]) -> dict:
    count = len(values)
    if count == 0:
        return _empty("no samples")
    ordered = sorted(float(value) for value in values)
    mean = math.fsum(ordered) / count
    if count < 2:
        stdev = None
        cv = None
        note = "one observation; sample standard deviation is null"
    else:
        variance = math.fsum((value - mean) ** 2 for value in ordered) / (count - 1)
        stdev = math.sqrt(variance)
        cv = None if mean == 0 else stdev / abs(mean)
        note = "descriptive statistics; not a significance test"
    rank = max(0, math.ceil(0.95 * count) - 1)
    if count % 2:
        median = ordered[count // 2]
    else:
        median = (ordered[count // 2 - 1] + ordered[count // 2]) / 2
    return {
        "count": count,
        "median": median,
        "mean": mean,
        "stdev": stdev,
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "coefficient_of_variation": None if cv is None else {
            "kind": "derived",
            "value": cv,
            "derivation": "sample stdev / abs(mean)",
        },
        "p95": ordered[rank],
        "note": note,
    }


def _empty(note: str) -> dict:
    return {
        "count": 0,
        "median": None,
        "mean": None,
        "stdev": None,
        "minimum": None,
        "maximum": None,
        "coefficient_of_variation": None,
        "p95": None,
        "note": note,
    }

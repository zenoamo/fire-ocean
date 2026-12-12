"""Sample summaries. n < 2 leaves the standard deviation null."""

from __future__ import annotations

import math


def summarize_samples(values: list[float]) -> dict:
    if not values:
        return {
            "n": 0,
            "median": None,
            "mean": None,
            "standard_deviation": None,
            "min": None,
            "max": None,
            "p95": None,
            "coefficient_of_variation": None,
            "kind": "unavailable",
        }
    ordered = sorted(values)
    n = len(ordered)
    mean = sum(ordered) / n
    if n < 2:
        deviation = None
        variation = None
    else:
        variance = sum((item - mean) ** 2 for item in ordered) / (n - 1)
        deviation = math.sqrt(variance)
        variation = None if mean == 0 else deviation / mean
    index = max(0, math.ceil(0.95 * n) - 1)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {
        "n": n,
        "median": median,
        "mean": mean,
        "standard_deviation": deviation,
        "min": ordered[0],
        "max": ordered[-1],
        "p95": ordered[index],
        "coefficient_of_variation": variation,
        "kind": "measured",
    }

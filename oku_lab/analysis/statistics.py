"""Descriptive statistics for repeated measurements.

A single observation has a null sample standard deviation and a null
coefficient of variation. This module does not compute a confidence
interval or a significance test.
"""

from __future__ import annotations

CV_NOTE_THRESHOLD = 0.2


def coefficient_of_variation(mean: float | None, stdev: float | None, count: int) -> float | None:
    """Sample coefficient of variation, stdev / |mean|.

    Null when fewer than two observations exist, when the standard
    deviation is null, or when the mean is zero.
    """
    if count < 2 or stdev is None or mean is None or mean == 0:
        return None
    return float(stdev) / abs(float(mean))


def describe_summary(summary: dict) -> dict:
    """Attach the coefficient of variation and reliability notes to a summary.

    ``confidence_interval`` and ``significance_test`` are always null.
    """
    count = int(summary["count"])
    mean = summary.get("mean")
    stdev = summary.get("stdev")
    cv = coefficient_of_variation(mean, stdev, count)
    warnings = []
    if count < 2:
        warnings.append(
            {
                "code": "single_observation",
                "message": (
                    "One observation. Sample standard deviation is null. "
                    "No confidence interval is reported."
                ),
            }
        )
    elif count < 3:
        warnings.append(
            {
                "code": "two_observations",
                "message": (
                    "Two observations. The sample standard deviation is descriptive. "
                    "No confidence interval or significance test is reported."
                ),
            }
        )
    if cv is not None and cv >= CV_NOTE_THRESHOLD:
        warnings.append(
            {
                "code": "high_coefficient_of_variation",
                "message": (
                    f"Coefficient of variation is {cv:.4f}. "
                    "This describes spread across repeats. It is not a significance test."
                ),
            }
        )
    return {
        "count": count,
        "mean": mean,
        "median": summary.get("median"),
        "stdev": stdev,
        "minimum": summary.get("minimum"),
        "maximum": summary.get("maximum"),
        "coefficient_of_variation": None if cv is None else {"kind": "derived", "value": cv, "derivation": "stdev / abs(mean)"},
        "confidence_interval": None,
        "significance_test": None,
        "warnings": warnings,
    }

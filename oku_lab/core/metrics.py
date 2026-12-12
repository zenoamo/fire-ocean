"""Summary statistics for repeated measurements.

The sample standard deviation is null when only one value was observed.
A stored zero would claim that variation was measured and found to be zero.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Summary:
    count: int
    mean: float
    median: float
    stdev: float | None
    minimum: float
    maximum: float
    kind: str

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "count": self.count,
            "mean": self.mean,
            "median": self.median,
            "stdev": self.stdev,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


def summarize(values: list[float], *, kind: str = "measured") -> Summary:
    """Summarize a non-empty series.

    ``stdev`` is the sample standard deviation (divisor n-1). It is null
    when ``count`` is 1.
    """
    if kind not in ("measured", "derived", "estimated"):
        raise ValueError("kind must be measured, derived, or estimated")
    if not values:
        raise ValueError("cannot summarize an empty series")
    cleaned = [float(v) for v in values]
    if any(math.isnan(v) or math.isinf(v) for v in cleaned):
        raise ValueError("summary inputs must be finite")
    stdev = statistics.stdev(cleaned) if len(cleaned) >= 2 else None
    return Summary(
        count=len(cleaned),
        mean=float(statistics.fmean(cleaned)),
        median=float(statistics.median(cleaned)),
        stdev=None if stdev is None else float(stdev),
        minimum=float(min(cleaned)),
        maximum=float(max(cleaned)),
        kind=kind,
    )


def milliseconds_per_step(elapsed_s: float, steps: int) -> float:
    """Derive milliseconds per step from a measured elapsed time."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    elapsed = float(elapsed_s)
    if elapsed < 0 or math.isnan(elapsed) or math.isinf(elapsed):
        raise ValueError("elapsed time must be finite and non-negative")
    return elapsed * 1000.0 / steps


def steps_per_second(elapsed_s: float, steps: int) -> float | None:
    """Derive throughput. Null when elapsed time is zero.

    An infinite rate is not written down: a zero-duration observation does
    not support a throughput figure.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    elapsed = float(elapsed_s)
    if elapsed < 0 or math.isnan(elapsed) or math.isinf(elapsed):
        raise ValueError("elapsed time must be finite and non-negative")
    if elapsed == 0.0:
        return None
    return steps / elapsed

"""Run control: memory preflight and sampled process RSS.

The preflight decision compares a caller-supplied estimate with memory
that is free at check time. The estimate is not a measurement. The RSS
samples are measurements, and a short spike can fall between samples.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class MemoryDecision:
    allowed: bool
    reason: str | None
    estimated_peak_bytes: int
    available_bytes: int
    available_source: str
    safety_limit_bytes: int
    safety_fraction: float

    def as_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "estimated_peak_bytes": {
                "kind": "estimated",
                "value": self.estimated_peak_bytes,
            },
            "available_bytes": {
                "kind": "measured",
                "value": self.available_bytes,
                "source": self.available_source,
            },
            "safety_limit_bytes": {
                "kind": "derived",
                "value": self.safety_limit_bytes,
                "formula": "floor(available_bytes * safety_fraction)",
            },
            "safety_fraction": self.safety_fraction,
            "rule": (
                "Start the case only when estimated_peak_bytes <= safety_limit_bytes."
            ),
        }


def decide_memory(
    estimated_peak_bytes: int,
    *,
    safety_fraction: float,
    available_bytes: int | None = None,
) -> MemoryDecision:
    """Decide whether a case may start.

    ``available_bytes`` overrides the live reading so tests can reproduce
    the comparison. A live reading is labeled as coming from psutil.
    """
    if isinstance(safety_fraction, bool) or not isinstance(safety_fraction, (int, float)):
        raise ValueError("safety_fraction must be a number")
    fraction = float(safety_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("safety_fraction must be in (0, 1]")
    if isinstance(estimated_peak_bytes, bool) or not isinstance(estimated_peak_bytes, int):
        raise ValueError("estimated_peak_bytes must be an integer")
    if estimated_peak_bytes < 0:
        raise ValueError("estimated_peak_bytes must be non-negative")
    if available_bytes is None:
        available = int(psutil.virtual_memory().available)
        source = "psutil.virtual_memory().available"
    else:
        if isinstance(available_bytes, bool) or not isinstance(available_bytes, int):
            raise ValueError("available_bytes must be an integer")
        if available_bytes < 0:
            raise ValueError("available_bytes must be non-negative")
        available = int(available_bytes)
        source = "caller"
    limit = int(available * fraction)
    if estimated_peak_bytes > limit:
        reason = (
            f"estimated peak {estimated_peak_bytes} bytes exceeds safety limit "
            f"{limit} bytes (floor of {fraction} * {available} bytes available). "
            "The peak figure is a capacity model, not a measurement. "
            "The case was not started."
        )
        return MemoryDecision(False, reason, estimated_peak_bytes, available, source, limit, fraction)
    return MemoryDecision(True, None, estimated_peak_bytes, available, source, limit, fraction)


class RssMonitor:
    """Sample process RSS on a background thread and at explicit checkpoints.

    ``peak_rss_bytes`` is the maximum sample observed. It is a measured
    lower bound: a spike shorter than the sample interval can be missed.
    Endpoint checkpoints are always included.
    """

    def __init__(self, interval_s: float = 0.02, process: psutil.Process | None = None) -> None:
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)):
            raise ValueError("interval_s must be a number")
        if float(interval_s) <= 0:
            raise ValueError("interval_s must be positive")
        self.interval_s = float(interval_s)
        self._process = process or psutil.Process()
        self.baseline_rss_bytes = 0
        self.peak_rss_bytes = 0
        self.sample_count = 0
        self.sampler_joined = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def checkpoint(self) -> int:
        rss = int(self._process.memory_info().rss)
        with self._lock:
            self.sample_count += 1
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
        return rss

    def __enter__(self) -> "RssMonitor":
        self._stop.clear()
        self.baseline_rss_bytes = self.checkpoint()
        self._thread = threading.Thread(target=self._loop, name="oku-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(1.0, self.interval_s * 5))
            self.sampler_joined = not thread.is_alive()
        try:
            self.checkpoint()
        except Exception:
            pass
        return False

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.checkpoint()
            except Exception:
                return

    def as_dict(self) -> dict:
        return {
            "kind": "measured",
            "peak_rss_bytes": self.peak_rss_bytes,
            "baseline_rss_bytes": self.baseline_rss_bytes,
            "rss_delta_bytes": self.peak_rss_bytes - self.baseline_rss_bytes,
            "sample_count": self.sample_count,
            "sample_interval_s": self.interval_s,
            "sampler_joined": self.sampler_joined,
            "limitation": (
                "Process RSS sampled at checkpoints and on a background interval. "
                "Spikes shorter than the interval can be missed, so peak_rss_bytes "
                "is a measured lower bound of the true peak."
            ),
        }

"""Thresholds the optimizer is allowed to cite.

These are policy choices, not measured optima.
"""

from __future__ import annotations


DEFAULT_POLICIES: dict = {
    "queue": {"high_depth": 8},
    "memory": {"pressure_ratio": 0.8},
    "compute": {"unmeasured_backend": "reference"},
    "network": {"external": False},
}


def load_policies(overrides: dict | None = None) -> dict:
    policies = {
        "queue": dict(DEFAULT_POLICIES["queue"]),
        "memory": dict(DEFAULT_POLICIES["memory"]),
        "compute": dict(DEFAULT_POLICIES["compute"]),
        "network": dict(DEFAULT_POLICIES["network"]),
    }
    if not overrides:
        return policies
    for name, values in overrides.items():
        if name not in policies or not isinstance(values, dict):
            raise ValueError(f"unknown policy section {name}")
        policies[name].update(values)
    high = policies["queue"]["high_depth"]
    ratio = policies["memory"]["pressure_ratio"]
    if isinstance(high, bool) or not isinstance(high, int) or high < 1:
        raise ValueError("queue.high_depth must be a positive integer")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < float(ratio) <= 1:
        raise ValueError("memory.pressure_ratio must be in (0, 1]")
    if policies["network"]["external"] is not False:
        raise ValueError("network.external must stay false")
    if policies["compute"]["unmeasured_backend"] != "reference":
        raise ValueError("unmeasured compute proposals stay on the reference backend")
    return policies

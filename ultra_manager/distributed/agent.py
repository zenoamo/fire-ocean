"""One compute agent. It runs the reference mix unless a test injects a handler.

Backend inventory defaults to the reference kernel so importing an agent
does not compile native code.
"""

from __future__ import annotations

import platform
import time

import numpy as np

from ultra_manager.distributed.protocol import DistributedProtocolError, utc_now
from ultra_manager.oku_kernels.reference.mix import KernelInputError, forward, mismatched, random_state, reverse

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

AGENT_STATES = ("STARTING", "READY", "BUSY", "DEGRADED", "OFFLINE", "STOPPED")
SAFE_N = 8192


class NodeAgent:
    def __init__(self, node_id: str, *, backends: tuple[str, ...] = ("reference",)) -> None:
        if not node_id:
            raise ValueError("node_id is required")
        self.node_id = node_id
        self.state = "STARTING"
        self.backends = backends
        self.running_tasks = 0
        self.completed_tasks = 0
        self.last_heartbeat = time.monotonic()
        self.host = _host_facts()

    def ready(self) -> None:
        if self.state == "STOPPED":
            raise RuntimeError(f"node {self.node_id} is stopped")
        self.state = "READY"

    def stop(self) -> None:
        self.state = "STOPPED"
        self.running_tasks = 0

    def heartbeat(self, now: float | None = None) -> dict:
        if self.state == "STOPPED":
            raise RuntimeError(f"node {self.node_id} is stopped")
        self.last_heartbeat = time.monotonic() if now is None else float(now)
        if self.state in ("STARTING", "DEGRADED", "OFFLINE"):
            self.state = "READY"
        return {"node_id": self.node_id, "state": self.state, "at": utc_now()}

    def describe(self) -> dict:
        return {
            "node_id": self.node_id,
            "state": self.state,
            "host": self.host,
            "backends": list(self.backends),
            "running_tasks": {"value": self.running_tasks, "kind": "measured", "unit": "tasks"},
            "completed_tasks": {"value": self.completed_tasks, "kind": "measured", "unit": "tasks"},
            "load": {"value": self.running_tasks, "kind": "measured", "unit": "tasks"},
        }

    def handle(self, message: dict) -> dict:
        kind = message.get("kind")
        if kind == "stop":
            self.stop()
            return {"node_id": self.node_id, "stopped": True}
        if kind == "heartbeat":
            return self.heartbeat()
        if kind != "task":
            raise DistributedProtocolError(f"unsupported kind {kind}")
        if self.state not in ("READY", "BUSY"):
            raise RuntimeError(f"node {self.node_id} is {self.state}")
        payload = message["payload"]
        if "reference" not in self.backends:
            raise RuntimeError("reference backend is not available on this node")
        self.state = "BUSY"
        self.running_tasks += 1
        started = time.perf_counter()
        try:
            result = _run_mix(payload)
        except (KernelInputError, DistributedProtocolError, ValueError) as exc:
            self.running_tasks = max(0, self.running_tasks - 1)
            self.state = "READY" if self.running_tasks == 0 else "BUSY"
            raise RuntimeError(str(exc)) from exc
        elapsed = time.perf_counter() - started
        self.running_tasks = max(0, self.running_tasks - 1)
        self.completed_tasks += 1
        self.state = "READY" if self.running_tasks == 0 else "BUSY"
        result.update(
            {
                "node_id": self.node_id,
                "task_id": payload.get("task_id"),
                "message_id": message.get("message_id"),
                "forward_s": {"value": elapsed, "kind": "measured", "unit": "seconds"},
                "started": True,
                "execution_state": "completed",
            }
        )
        return result


def _run_mix(payload: dict) -> dict:
    n = payload.get("n")
    seed = payload.get("seed", 0)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > SAFE_N:
        raise DistributedProtocolError(f"n must be an integer from 1 to {SAFE_N}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DistributedProtocolError("seed must be an integer")
    state_a, state_b = random_state(n, seed)
    original_a, original_b = state_a.copy(), state_b.copy()
    ref_a, ref_b = state_a.copy(), state_b.copy()
    forward(ref_a, ref_b)
    forward(state_a, state_b)
    mismatch = mismatched(state_a, state_b, ref_a, ref_b)
    reverse(state_a, state_b)
    restored = bool(np.array_equal(state_a, original_a) and np.array_equal(state_b, original_b))
    return {
        "backend": "reference",
        "n": n,
        "seed": seed,
        "numeric_mismatch_vs_reference": {"value": mismatch, "kind": "measured", "unit": "elements"},
        "reversible": {"value": restored, "kind": "measured"},
        "exact": mismatch == 0 and restored,
    }


def _host_facts() -> dict:
    memory = {"value": None, "kind": "unavailable", "unit": "bytes"}
    cpu_count = {"value": None, "kind": "unavailable", "unit": "cpus"}
    if psutil is not None:
        memory = {
            "value": int(psutil.virtual_memory().total),
            "kind": "measured",
            "unit": "bytes",
        }
        cpu_count = {"value": int(psutil.cpu_count() or 0), "kind": "measured", "unit": "cpus"}
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "cpu_count": cpu_count,
        "memory_total_bytes": memory,
    }

"""Mark nodes failed when their heartbeat is late.

``stopped`` is an operator state and is left alone. A later pulse can
bring a ``failed`` node back to ``ready``. A pulse does not restart a
node that was stopped.
"""

from __future__ import annotations

import time

from ultra_manager.nodes.registry import NodeError, Registry


class HeartbeatMonitor:
    def __init__(self, registry: Registry, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise ValueError("heartbeat timeout must be positive")
        self.registry = registry
        self.timeout_s = float(timeout_s)

    def pulse(self, node_id: str, now: float | None = None) -> None:
        node = self.registry.get(node_id)
        if node.status == "stopped":
            raise NodeError(f"node {node_id} is stopped")
        node.last_heartbeat = time.monotonic() if now is None else float(now)
        if node.status in ("starting", "degraded", "failed"):
            node.status = "ready"

    def sweep(self, now: float | None = None) -> list[str]:
        moment = time.monotonic() if now is None else float(now)
        changed: list[str] = []
        for node in self.registry.list():
            if node.status == "stopped" or node.last_heartbeat is None:
                continue
            if moment - node.last_heartbeat > self.timeout_s and node.status != "failed":
                node.status = "failed"
                changed.append(node.node_id)
        return changed

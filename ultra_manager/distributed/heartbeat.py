"""Heartbeat ages and the resulting node state."""

from __future__ import annotations

import time

from ultra_manager.distributed.agent import NodeAgent


class AgentHeartbeat:
    def __init__(self, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout must be positive")
        self.timeout_s = float(timeout_s)

    def pulse(self, agent: NodeAgent, now: float | None = None) -> None:
        agent.heartbeat(now)

    def sweep(self, agents: list[NodeAgent], now: float | None = None) -> list[str]:
        moment = time.monotonic() if now is None else float(now)
        changed = []
        for agent in agents:
            if agent.state in ("STOPPED", "OFFLINE"):
                continue
            if moment - agent.last_heartbeat > self.timeout_s:
                agent.state = "OFFLINE"
                changed.append(agent.node_id)
        return changed

"""Node identity and lifecycle status.

Status values used by the heartbeat monitor and the dispatcher:

starting, ready, degraded, stopped, failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class NodeError(ValueError):
    """A node id is unknown or already registered."""


STATUSES = ("starting", "ready", "degraded", "stopped", "failed")


@dataclass
class Node:
    node_id: str
    role: str
    status: str = "starting"
    capabilities: tuple[str, ...] = ()
    last_heartbeat: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "role": self.role,
            "status": self.status,
            "capabilities": list(self.capabilities),
            "last_heartbeat": self.last_heartbeat,
            "metadata": dict(self.metadata),
        }


class Registry:
    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}

    def register(
        self,
        node_id: str,
        *,
        role: str,
        capabilities: list[str] | tuple[str, ...] = (),
        metadata: dict | None = None,
    ) -> Node:
        if not node_id or not role:
            raise NodeError("node_id and role are required")
        if node_id in self._nodes:
            raise NodeError(f"node {node_id} is already registered")
        node = Node(
            node_id=node_id,
            role=role,
            capabilities=tuple(capabilities),
            metadata={} if metadata is None else dict(metadata),
        )
        self._nodes[node_id] = node
        return node

    def get(self, node_id: str) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise NodeError(f"unknown node {node_id}") from exc

    def list(self) -> list[Node]:
        return [self._nodes[key] for key in sorted(self._nodes)]

    def set_status(self, node_id: str, status: str) -> Node:
        if status not in STATUSES:
            raise NodeError(f"unknown status {status}")
        node = self.get(node_id)
        node.status = status
        return node

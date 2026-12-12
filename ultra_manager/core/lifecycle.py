"""Process states for one Ultra Manager instance."""

from __future__ import annotations


class LifecycleError(RuntimeError):
    """The requested transition is not legal from the current state."""


class Lifecycle:
    def __init__(self) -> None:
        self.state = "created"

    def transition(self, new: str) -> None:
        allowed = {
            "created": {"starting"},
            "starting": {"running", "failed"},
            "running": {"stopping", "failed"},
            "stopping": {"stopped", "failed"},
            "stopped": {"starting"},
            "failed": set(),
        }
        if new not in allowed.get(self.state, set()):
            raise LifecycleError(f"cannot move from {self.state} to {new}")
        self.state = new

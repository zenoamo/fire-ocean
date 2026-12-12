"""Offline detection and retry selection.

A running task without a result becomes indeterminate and is not queued
again. Assigned work that never started may be retried up to the limit.
"""

from __future__ import annotations

from ultra_manager.distributed.agent import NodeAgent
from ultra_manager.distributed.dispatcher import DistributedDispatcher
from ultra_manager.distributed.heartbeat import AgentHeartbeat
from ultra_manager.oku_runtime.checkpoint import CheckpointError, load_task_checkpoint


class RecoveryManager:
    def __init__(self, dispatcher: DistributedDispatcher, heartbeat: AgentHeartbeat) -> None:
        self.dispatcher = dispatcher
        self.heartbeat = heartbeat
        self.events: list[dict] = []

    def sweep(self, agents: list[NodeAgent], now: float | None = None) -> list[dict]:
        offline = set(self.heartbeat.sweep(agents, now))
        events = []
        for task in list(self.dispatcher._tasks.values()):
            if task.node_id not in offline:
                continue
            node_id = task.node_id
            if task.result is not None:
                action = "keep"
                reason = "stored result was not replayed"
            elif task.started:
                task.state = "FAILED"
                task.error = "indeterminate: started without a stored result"
                action = "indeterminate"
                reason = task.error
            else:
                decision = self.dispatcher.review_for_retry(task.task_id)
                action = decision.action
                reason = decision.reason
            event = {
                "kind": "task",
                "task_id": task.task_id,
                "node_id": node_id,
                "action": action,
                "reason": reason,
            }
            events.append(event)
            self.events.append(event)
        for node_id in sorted(offline):
            event = {"kind": "offline", "subject": node_id, "detail": "heartbeat timeout"}
            events.append(event)
            self.events.append(event)
        return events

    def resume_checkpoint(self, path) -> dict:
        try:
            payload = load_task_checkpoint(path)
        except CheckpointError:
            self._event("checkpoint_rejected", str(path), "incomplete or hash mismatch")
            raise
        self._event("checkpoint_resume", str(payload["task_id"]), "hash matched")
        return payload

    def _event(self, kind: str, subject: str, detail: str) -> None:
        self.events.append({"kind": kind, "subject": subject, "detail": detail})

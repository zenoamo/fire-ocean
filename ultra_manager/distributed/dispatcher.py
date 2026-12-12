"""Assign each task id once. A second submission returns the original record."""

from __future__ import annotations

from dataclasses import dataclass, field

from ultra_manager.distributed.agent import NodeAgent
from ultra_manager.distributed.retry_policy import RetryDecision, decide_retry


class DuplicateTask(RuntimeError):
    """This task id was already accepted."""


class DispatchError(RuntimeError):
    """No suitable node can take the task."""


@dataclass
class DistributedTask:
    task_id: str
    payload: dict
    state: str = "PENDING"
    node_id: str | None = None
    idempotent: bool = False
    started: bool = False
    attempts: int = 0
    result: dict | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "state": self.state,
            "node_id": self.node_id,
            "idempotent": self.idempotent,
            "started": self.started,
            "attempts": self.attempts,
            "result": self.result,
            "error": self.error,
        }


@dataclass
class DistributedDispatcher:
    max_retries: int = 1
    _tasks: dict[str, DistributedTask] = field(default_factory=dict)

    def submit(self, task_id: str, payload: dict, *, idempotent: bool = False) -> DistributedTask:
        existing = self._tasks.get(task_id)
        if existing is not None:
            raise DuplicateTask(f"task {task_id} is {existing.state}")
        task = DistributedTask(task_id=task_id, payload=dict(payload), idempotent=idempotent)
        task.payload["task_id"] = task_id
        self._tasks[task_id] = task
        return task

    def get(self, task_id: str) -> DistributedTask:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise DispatchError(f"unknown task {task_id}") from exc

    def choose(self, agents: list[NodeAgent]) -> NodeAgent:
        ready = [agent for agent in agents if agent.state == "READY" and "reference" in agent.backends]
        if not ready:
            raise DispatchError("no ready node")
        ready.sort(key=lambda agent: (agent.running_tasks, agent.node_id))
        return ready[0]

    def assign(self, task_id: str, agents: list[NodeAgent]) -> DistributedTask:
        task = self.get(task_id)
        if task.state not in ("PENDING", "RETRYING"):
            raise DispatchError(f"task {task_id} cannot be assigned from {task.state}")
        agent = self.choose(agents)
        task.node_id = agent.node_id
        task.state = "ASSIGNED"
        task.attempts += 1
        return task

    def apply_reply(self, task_id: str, reply: dict) -> DistributedTask:
        task = self.get(task_id)
        body = reply.get("payload", reply)
        if reply.get("kind") == "error" or body.get("error"):
            task.started = bool(body.get("started", False))
            task.error = str(body.get("error", "node error"))
            task.state = "FAILED"
            return task
        task.started = bool(body.get("started", True))
        task.result = body
        task.state = "COMPLETED"
        return task

    def mark_running(self, task_id: str) -> None:
        task = self.get(task_id)
        task.state = "RUNNING"
        task.started = True

    def cancel(self, task_id: str) -> DistributedTask:
        task = self.get(task_id)
        if task.state == "COMPLETED":
            raise DispatchError("completed task cannot be cancelled")
        task.state = "CANCELLED"
        return task

    def review_for_retry(self, task_id: str) -> RetryDecision:
        task = self.get(task_id)
        decision = decide_retry(
            state=task.state,
            started=task.started,
            has_result=task.result is not None,
            idempotent=task.idempotent,
            attempts=task.attempts,
            max_retries=self.max_retries,
        )
        if decision.action == "retry":
            task.state = "RETRYING"
            task.node_id = None
        elif decision.action == "indeterminate":
            task.state = "FAILED"
            task.error = decision.reason
        return decision

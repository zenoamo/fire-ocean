"""Assign each task id once, to one ready node.

A task that is queued, assigned, or running cannot be submitted again.
Terminal tasks stay in the history so the same id is still rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ultra_manager.nodes.registry import Registry
from ultra_manager.tasks.queue import TaskQueue


class TaskError(RuntimeError):
    """The task cannot move to the requested state."""


class DuplicateTaskError(TaskError):
    """This task id was already accepted."""


class NoReadyNode(TaskError):
    """No ready node can take the next task."""


ACTIVE = ("queued", "assigned", "running")
TERMINAL = ("succeeded", "failed")


@dataclass
class Task:
    task_id: str
    op: str
    payload: dict
    status: str = "queued"
    node_id: str | None = None
    error: str | None = None
    result: dict | None = None
    attempts: int = 0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "op": self.op,
            "payload": self.payload,
            "status": self.status,
            "node_id": self.node_id,
            "error": self.error,
            "result": self.result,
            "attempts": self.attempts,
        }


@dataclass
class Dispatcher:
    queue: TaskQueue
    _tasks: dict[str, Task] = field(default_factory=dict)
    _load: dict[str, int] = field(default_factory=dict)

    def submit(self, task_id: str, op: str, payload: dict) -> Task:
        if task_id in self._tasks:
            raise DuplicateTaskError(f"task {task_id} already exists with status {self._tasks[task_id].status}")
        if not op:
            raise TaskError("op is required")
        task = Task(task_id=task_id, op=op, payload=dict(payload))
        self.queue.enqueue(task_id)
        self._tasks[task_id] = task
        return task

    def get(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise TaskError(f"unknown task {task_id}") from exc

    def dispatch_next(self, registry: Registry) -> Task | None:
        ready = [node for node in registry.list() if node.status == "ready"]
        if self.queue.depth() == 0:
            return None
        if not ready:
            raise NoReadyNode("no ready node")
        ready.sort(key=lambda node: (self._load.get(node.node_id, 0), node.node_id))
        chosen = ready[0]
        task_id = self.queue.dequeue()
        assert task_id is not None
        task = self.get(task_id)
        if task.status != "queued":
            raise TaskError(f"task {task_id} is {task.status}, not queued")
        task.status = "assigned"
        task.node_id = chosen.node_id
        task.attempts += 1
        self._load[chosen.node_id] = self._load.get(chosen.node_id, 0) + 1
        return task

    def start(self, task_id: str) -> Task:
        task = self.get(task_id)
        if task.status != "assigned":
            raise TaskError(f"task {task_id} cannot start from {task.status}")
        task.status = "running"
        return task

    def succeed(self, task_id: str, result: dict) -> Task:
        task = self.get(task_id)
        if task.status != "running":
            raise TaskError(f"task {task_id} cannot succeed from {task.status}")
        task.status = "succeeded"
        task.result = result
        self._release(task)
        return task

    def fail(self, task_id: str, error: str) -> Task:
        task = self.get(task_id)
        if task.status in TERMINAL:
            raise TaskError(f"task {task_id} is already {task.status}")
        if task.status == "queued" and self.queue.contains(task_id):
            raise TaskError("queued tasks leave through dispatch; refuse to drop the id silently")
        task.status = "failed"
        task.error = error
        self._release(task)
        return task

    def fail_queued(self, task_id: str, error: str) -> Task:
        """Remove a queued id after ``NoReadyNode`` or before assignment.

        The id is taken off the queue here so it cannot be assigned later.
        """
        task = self.get(task_id)
        if task.status != "queued":
            return self.fail(task_id, error)
        kept: list[str] = []
        while True:
            item = self.queue.dequeue()
            if item is None:
                break
            if item != task_id:
                kept.append(item)
        for item in kept:
            self.queue.enqueue(item)
        task.status = "failed"
        task.error = error
        return task

    def _release(self, task: Task) -> None:
        if task.node_id is None:
            return
        current = self._load.get(task.node_id, 0)
        self._load[task.node_id] = max(0, current - 1)

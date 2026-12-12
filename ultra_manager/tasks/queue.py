"""Bounded FIFO of task ids waiting to be assigned."""

from __future__ import annotations

from collections import deque


class QueueFull(RuntimeError):
    """The queue is at its configured limit."""


class TaskQueue:
    def __init__(self, max_size: int) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        self.max_size = max_size
        self._items: deque[str] = deque()

    def enqueue(self, task_id: str) -> None:
        if len(self._items) >= self.max_size:
            raise QueueFull(f"queue is full ({self.max_size})")
        self._items.append(task_id)

    def dequeue(self) -> str | None:
        if not self._items:
            return None
        return self._items.popleft()

    def depth(self) -> int:
        return len(self._items)

    def contains(self, task_id: str) -> bool:
        return task_id in self._items

    def resize(self, max_size: int) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        if max_size < len(self._items):
            raise ValueError("new limit is below the current depth")
        self.max_size = max_size

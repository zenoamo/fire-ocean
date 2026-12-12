"""Queue limits, assignment, and single execution."""

from __future__ import annotations

import pytest

from ultra_manager.nodes.registry import Registry
from ultra_manager.tasks.dispatcher import Dispatcher, DuplicateTaskError, NoReadyNode, TaskError
from ultra_manager.tasks.queue import QueueFull, TaskQueue


def _ready(name: str = "n1") -> Registry:
    registry = Registry()
    node = registry.register(name, role="worker", capabilities=["reference"])
    node.status = "ready"
    return registry


def test_queue_bounds_and_order():
    queue = TaskQueue(2)
    queue.enqueue("a")
    queue.enqueue("b")
    with pytest.raises(QueueFull):
        queue.enqueue("c")
    assert queue.dequeue() == "a"
    assert queue.depth() == 1


def test_dispatch_is_deterministic_and_not_repeated():
    dispatcher = Dispatcher(TaskQueue(8))
    registry = _ready("b")
    registry.register("a", role="worker")
    registry.get("a").status = "ready"
    first = dispatcher.submit("t1", "reversible_mix", {"n": 4})
    assert first.status == "queued"
    assigned = dispatcher.dispatch_next(registry)
    assert assigned is not None
    assert assigned.node_id == "a"
    assert assigned.attempts == 1
    dispatcher.start(assigned.task_id)
    with pytest.raises(TaskError):
        dispatcher.start(assigned.task_id)
    with pytest.raises(DuplicateTaskError):
        dispatcher.submit("t1", "reversible_mix", {"n": 4})
    dispatcher.succeed(assigned.task_id, {"ok": True})
    assert dispatcher.get("t1").status == "succeeded"


def test_no_ready_node_leaves_the_id_queued_until_fail_queued():
    dispatcher = Dispatcher(TaskQueue(4))
    registry = Registry()
    registry.register("n1", role="worker")
    dispatcher.submit("t1", "reversible_mix", {"n": 4})
    with pytest.raises(NoReadyNode):
        dispatcher.dispatch_next(registry)
    assert dispatcher.queue.contains("t1")
    dispatcher.fail_queued("t1", "no ready node")
    assert dispatcher.get("t1").status == "failed"
    assert not dispatcher.queue.contains("t1")

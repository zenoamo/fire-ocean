"""Connect communication, tasks, proposals, and the kernel runtime.

MDO never calls the executor. This object passes proposals across that
boundary and records the validation result.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from ultra_manager.communication.protocol import new_message
from ultra_manager.communication.router import DeliveryError, Router, RoutingError
from ultra_manager.communication.transport import LocalTransport, TransportError
from ultra_manager.core.lifecycle import Lifecycle, LifecycleError
from ultra_manager.mdo.engine import MDOEngine
from ultra_manager.monitoring.health import assess
from ultra_manager.monitoring.metrics import MetricLog
from ultra_manager.nodes.heartbeat import HeartbeatMonitor
from ultra_manager.nodes.registry import NodeError, Registry
from ultra_manager.oku_kernels.loader import BackendUnavailable
from ultra_manager.oku_kernels.reference.mix import KernelInputError
from ultra_manager.adaptive.controller import AdaptiveController
from ultra_manager.distributed.coordinator import DistributedCoordinator
from ultra_manager.monitoring.views import adaptive_view, distributed_view, runtime_view
from ultra_manager.oku_runtime.checkpoint import CheckpointError
from ultra_manager.oku_runtime.executor import Executor, InputError
from ultra_manager.oku_runtime.identity import configuration_hash, runtime_document
from ultra_manager.oku_runtime.memory import BudgetExceeded
from ultra_manager.oku_runtime.scheduler import DuplicateExecution
from ultra_manager.tasks.dispatcher import Dispatcher, DuplicateTaskError, NoReadyNode, TaskError
from ultra_manager.tasks.queue import TaskQueue


class Coordinator:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.lifecycle = Lifecycle()
        self.transport = LocalTransport()
        self.router = Router(self.transport)
        self.registry = Registry()
        self.heartbeats = HeartbeatMonitor(self.registry, float(config["heartbeat_timeout_s"]))
        self.queue = TaskQueue(int(config["max_queue"]))
        self.dispatcher = Dispatcher(self.queue)
        self.mdo = MDOEngine()
        self.runtime = Executor(
            memory_budget_bytes=int(config["memory_budget_bytes"]),
            max_elements=int(config["max_elements"]),
            kernel_order=list(config["kernel_order"]),
            max_queue=int(config["max_queue"]),
        )
        self.metrics = MetricLog()
        self.router.register("monitor", self._on_monitor)
        self.last_validation: dict | None = None
        self.last_proposals: list[dict] = []
        self.adaptive = AdaptiveController(config)
        self.distributed = DistributedCoordinator(config)
        self.last_backend: str | None = None
        self.last_execution_s: float | None = None
        self.runtime_task_count = 0

    def start(self) -> None:
        self.lifecycle.transition("starting")
        self.transport.open()
        self.lifecycle.transition("running")

    def stop(self) -> None:
        self.distributed.close()
        if self.lifecycle.state == "stopped":
            return
        self.lifecycle.transition("stopping")
        self.transport.close()
        self.lifecycle.transition("stopped")

    def register_node(self, node_id: str, *, role: str, capabilities: list[str]) -> dict:
        self._require_running()
        node = self.registry.register(node_id, role=role, capabilities=capabilities)
        self.router.register(node_id, self._on_node)
        self.heartbeats.pulse(node_id)
        return node.to_dict()

    def stop_node(self, node_id: str) -> dict:
        self._require_running()
        node = self.registry.set_status(node_id, "stopped")
        return node.to_dict()

    def submit(self, op: str, payload: dict, *, task_id: str | None = None) -> dict:
        self._require_running()
        self.heartbeats.sweep()
        identifier = task_id or uuid.uuid4().hex
        task = self.dispatcher.submit(identifier, op, payload)
        try:
            assigned = self.dispatcher.dispatch_next(self.registry)
        except NoReadyNode as exc:
            self.dispatcher.fail_queued(task.task_id, str(exc))
            self.metrics.error("dispatch")
            return self.dispatcher.get(task.task_id).to_dict()
        if assigned is None:
            self.dispatcher.fail_queued(task.task_id, "queue did not yield a task")
            self.metrics.error("dispatch")
            return self.dispatcher.get(task.task_id).to_dict()
        try:
            self.dispatcher.start(assigned.task_id)
            self.router.route(
                new_message(
                    "assign",
                    "manager",
                    assigned.node_id or "",
                    {"task_id": assigned.task_id, "op": assigned.op},
                )
            )
        except (RoutingError, TransportError, DeliveryError, TaskError, NodeError) as exc:
            self.dispatcher.fail(assigned.task_id, str(exc))
            self.metrics.error("communication")
            return self.dispatcher.get(assigned.task_id).to_dict()
        snapshot = self.metrics.snapshot(
            queue_depth=self.queue.depth(),
            message_count=self.transport.sent,
            message_bytes=self.transport.bytes,
            memory_budget_bytes=self.runtime.memory.limit_bytes,
        )
        proposals = self.mdo.propose(snapshot)
        self.last_proposals = [item.to_dict() for item in proposals]
        validation = self.runtime.validate(proposals)
        validation = self.runtime.apply(
            validation,
            enabled=bool(self.config["mdo"]["apply_changes"]),
            on_queue_cap=self.queue.resize,
        )
        self.last_validation = validation
        try:
            result = self._execute(assigned.task_id, assigned.op, payload)
        except (
            InputError,
            BudgetExceeded,
            BackendUnavailable,
            KernelInputError,
            DuplicateExecution,
            CheckpointError,
            TaskError,
        ) as exc:
            self.dispatcher.fail(assigned.task_id, str(exc))
            self.metrics.error("runtime")
            failed = self.dispatcher.get(assigned.task_id).to_dict()
            failed["proposals"] = self.last_proposals
            failed["validation"] = validation
            return failed
        result["proposals"] = self.last_proposals
        result["validation"] = validation
        result["configuration_hash"] = configuration_hash(runtime_document(self.config))
        self.last_backend = result.get("backend")
        self.last_execution_s = float(result["forward_s"]["value"])
        self.runtime_task_count += 1
        self.metrics.note_forward(self.last_execution_s)
        try:
            self.router.route(
                new_message("result", "manager", "monitor", {"task_id": assigned.task_id, "status": "succeeded"})
            )
        except (RoutingError, TransportError, DeliveryError):
            self.metrics.error("monitor")
        self.dispatcher.succeed(assigned.task_id, result)
        return self.dispatcher.get(assigned.task_id).to_dict()

    def adapt(self, snapshot: dict, **kwargs) -> dict:
        return self.adaptive.run(snapshot, **kwargs)

    def observability(self) -> dict:
        cycle = self.adaptive.history.cycles[-1] if self.adaptive.history.cycles else None
        return {
            "distributed": distributed_view(self.distributed.node_report(), self.distributed.task_report()),
            "adaptive": adaptive_view(cycle, self.adaptive.last_verdict),
            "runtime": runtime_view(
                backend=self.last_backend,
                execution_time_s=self.last_execution_s,
                memory_usage=self.metrics.rss(),
                task_count=self.runtime_task_count,
                error_count=self.metrics.error_count,
            ),
        }

    def perceive(self, text: str, *, source_id: str = "inline") -> dict:
        from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator

        section = self.config.get("perception") if isinstance(self.config.get("perception"), dict) else {}
        return PerceptionOrchestrator(section).run_text(text, source_id=source_id).to_dict()

    def health(self) -> dict:
        return assess(
            lifecycle=self.lifecycle.state,
            node_statuses=[node.status for node in self.registry.list()],
            error_count=self.metrics.error_count,
        )

    def restore(self, path: Path) -> dict:
        return self.runtime.restore(path)

    def _execute(self, task_id: str, op: str, payload: dict) -> dict:
        if op != "reversible_mix":
            raise InputError(f"unknown op {op}")
        n = payload.get("n")
        seed = payload.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise InputError("seed must be an integer")
        checkpoint = payload.get("checkpoint")
        checkpoint_path = None if checkpoint is None else Path(checkpoint)
        backend = payload.get("backend")
        if backend is not None and not isinstance(backend, str):
            raise InputError("backend must be a string")
        return self.runtime.execute(
            task_id=task_id,
            n=n,
            seed=seed,
            backend=backend,
            check_reverse=bool(payload.get("check_reverse", True)),
            checkpoint_path=checkpoint_path,
        )

    def _require_running(self) -> None:
        if self.lifecycle.state != "running":
            raise LifecycleError(f"manager is {self.lifecycle.state}, not running")

    def _on_node(self, message) -> dict:
        return {"accepted": True, "task_id": message.payload.get("task_id")}

    def _on_monitor(self, message) -> dict:
        self.metrics.note_feedback()
        return {"recorded": True, "task_id": message.payload.get("task_id")}

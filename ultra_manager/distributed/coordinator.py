"""Wire in-process agents, a stdio worker, and optional loopback TCP.

Nothing here opens a socket or a process until a method asks for it.
``tcp_enabled`` defaults to false.
"""

from __future__ import annotations

import time

from ultra_manager.distributed.agent import NodeAgent
from ultra_manager.distributed.dispatcher import DispatchError, DistributedDispatcher
from ultra_manager.distributed.heartbeat import AgentHeartbeat
from ultra_manager.distributed.node_health import summarize_nodes
from ultra_manager.distributed.protocol import encode_message
from ultra_manager.distributed.recovery import RecoveryManager
from ultra_manager.distributed.transport import InProcessTransport, LocalProcessTransport, TCPTransport, TransportClosed


class DistributedCoordinator:
    def __init__(self, config: dict) -> None:
        section = config.get("distributed") if isinstance(config.get("distributed"), dict) else {}
        self.tcp_enabled = bool(section.get("tcp_enabled", False))
        allow = section.get("allowlist", ["127.0.0.1"])
        self.allowlist = tuple(allow)
        self.timeout_s = float(section.get("read_timeout_s", 2))
        self.agents: list[NodeAgent] = []
        self.dispatcher = DistributedDispatcher(max_retries=int(section.get("max_retries", 1)))
        self.heartbeat = AgentHeartbeat(float(section.get("heartbeat_timeout_s", 5)))
        self.recovery = RecoveryManager(self.dispatcher, self.heartbeat)
        self.inprocess = InProcessTransport()
        self._processes: list[LocalProcessTransport] = []
        self.communication_latency_s: list[float] = []
        self.task_latency_s: list[float] = []

    def add_agent(self, node_id: str) -> NodeAgent:
        agent = NodeAgent(node_id)
        agent.ready()
        self.agents.append(agent)
        return agent

    def submit_inprocess(self, task_id: str, payload: dict, *, idempotent: bool = False) -> dict:
        self.dispatcher.submit(task_id, payload, idempotent=idempotent)
        try:
            assigned = self.dispatcher.assign(task_id, self.agents)
        except DispatchError as exc:
            task = self.dispatcher.get(task_id)
            task.state = "FAILED"
            task.error = str(exc)
            return task.to_dict()
        agent = next(item for item in self.agents if item.node_id == assigned.node_id)
        raw = encode_message("task", "manager", assigned.node_id, assigned.payload)
        self.dispatcher.mark_running(task_id)
        started = time.perf_counter()
        try:
            reply = self.inprocess.request(raw, agent.handle)
        except Exception as exc:
            self.communication_latency_s.append(time.perf_counter() - started)
            self.dispatcher.apply_reply(
                task_id,
                {"kind": "error", "payload": {"error": str(exc), "task_id": task_id, "started": True}},
            )
            return self.dispatcher.get(task_id).to_dict()
        self.communication_latency_s.append(time.perf_counter() - started)
        forward = reply.get("forward_s")
        if isinstance(forward, dict) and isinstance(forward.get("value"), (int, float)):
            self.task_latency_s.append(float(forward["value"]))
        self.dispatcher.apply_reply(task_id, {"kind": "result", "payload": reply})
        return self.dispatcher.get(task_id).to_dict()

    def submit_process(self, task_id: str, payload: dict, *, timeout_s: float | None = None, argv: list[str] | None = None) -> dict:
        transport = LocalProcessTransport(timeout_s=self.timeout_s if timeout_s is None else timeout_s, argv=argv)
        self._processes.append(transport)
        raw = encode_message("task", "manager", "process-worker", {**payload, "task_id": task_id})
        try:
            transport.start()
            started = time.perf_counter()
            reply = transport.request(raw)
            self.communication_latency_s.append(time.perf_counter() - started)
            return reply
        finally:
            transport.stop()

    def submit_tcp(self, task_id: str, payload: dict) -> dict:
        tcp = TCPTransport(
            enabled=self.tcp_enabled,
            allowlist=self.allowlist,
            external_network=False,
            timeout_s=self.timeout_s,
        )
        agent = NodeAgent("tcp-worker")
        agent.ready()
        host, port = tcp.serve_one(agent.handle)
        raw = encode_message("task", "manager", "tcp-worker", {**payload, "task_id": task_id})
        started = time.perf_counter()
        reply = tcp.request(host, port, raw)
        self.communication_latency_s.append(time.perf_counter() - started)
        return reply

    def node_report(self) -> dict:
        return summarize_nodes(self.agents)

    def task_report(self) -> dict:
        states = [task.state for task in self.dispatcher._tasks.values()]

        def count(*names: str) -> dict:
            return {"value": sum(1 for state in states if state in names), "kind": "measured", "unit": "tasks"}

        retries = sum(max(0, task.attempts - 1) for task in self.dispatcher._tasks.values())
        return {
            "queued_tasks": count("PENDING", "ASSIGNED", "RETRYING"),
            "running_tasks": count("RUNNING"),
            "completed_tasks": count("COMPLETED"),
            "failed_tasks": count("FAILED"),
            "retry_count": {"value": retries, "kind": "measured", "unit": "retries"},
            "task_latency_s": _latency(self.task_latency_s),
            "communication_latency_s": _latency(self.communication_latency_s),
        }

    def close(self) -> None:
        for transport in list(self._processes):
            transport.stop()
        self._processes.clear()


def _latency(values: list[float]) -> dict:
    if not values:
        return {"value": None, "kind": "unavailable", "unit": "seconds", "note": "no sample"}
    return {"value": values[-1], "kind": "measured", "unit": "seconds", "note": "latest sample, not a peak"}


# Re-exported for callers that catch a closed transport.
__all__ = ["DistributedCoordinator", "TransportClosed"]

"""Small, time-bounded checks for distribution and adaptive control.

Timings are measurements of this process. Caller-supplied acceptance
samples are labeled and are not kernel timings.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from ultra_manager.adaptive.controller import AdaptiveController
from ultra_manager.adaptive.validator import validate_changes
from ultra_manager.core.manager import load_config
from ultra_manager.distributed.coordinator import DistributedCoordinator
from ultra_manager.distributed.transport import TransportClosed
from ultra_manager.oku_runtime.checkpoint import save_task_checkpoint
from ultra_manager.oku_runtime.identity import configuration_hash, runtime_document
from ultra_manager.oku_runtime.stats import summarize


def run_suite(output: Path | None = None) -> dict:
    work = Path(tempfile.mkdtemp(prefix="ultra-manager-bench-")) if output is None else Path(output).parent
    work.mkdir(parents=True, exist_ok=True)
    config = load_config()
    scenarios = []
    for name, func in (
        ("single_process", _single_process),
        ("multiple_processes", _multiple_processes),
        ("two_agents", _two_agents),
        ("node_stop", _node_stop),
        ("communication_timeout", _communication_timeout),
        ("task_retry", _task_retry),
        ("duplicate_task_id", _duplicate_task_id),
        ("mdo_candidates", _mdo_candidates),
        ("candidate_validator", _candidate_validator),
        ("shadow_mode", _shadow_mode),
        ("controlled_apply", _controlled_apply),
        ("rollback", _rollback),
        ("checkpoint_restore", lambda: _checkpoint_restore(work)),
    ):
        started = time.perf_counter()
        try:
            detail = func()
            error = None
            ok = True
        except Exception as exc:  # noqa: BLE001 - the suite records the scenario, then continues
            detail = None
            error = f"{type(exc).__name__}: {exc}"
            ok = False
        scenarios.append(
            {
                "name": name,
                "ok": ok,
                "error": error,
                "elapsed_s": {"value": time.perf_counter() - started, "kind": "measured", "unit": "seconds"},
                "detail": detail,
            }
        )
    document = {
        "configuration_hash": configuration_hash(runtime_document(config)),
        "adaptive_mode": config["adaptive"]["mode"],
        "tcp_enabled": config["distributed"]["tcp_enabled"],
        "external_network": config["external_network"],
        "scenarios": scenarios,
        "note": "Caller-supplied samples in controlled_apply are not kernel timings. Shadow timings are measured and are not a speedup claim.",
    }
    if output is not None:
        Path(output).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return document


def _limits() -> dict:
    return {
        "max_queue": 64,
        "memory_budget_bytes": 33554432,
        "adaptive": {"mode": "proposal_only", "allow_controlled_apply": False, "min_repeats": 5, "time_limit_s": 2},
    }


def _single_process() -> dict:
    coord = DistributedCoordinator(_limits())
    coord.add_agent("only")
    task = coord.submit_inprocess("solo", {"n": 32, "seed": 1})
    if task["state"] != "COMPLETED" or task["result"]["reversible"]["value"] is not True:
        raise RuntimeError(task.get("error") or task["state"])
    timings = [float(task["result"]["forward_s"]["value"])]
    for index in range(4):
        extra = coord.submit_inprocess(f"solo-{index}", {"n": 32, "seed": index})
        timings.append(float(extra["result"]["forward_s"]["value"]))
    return {"state": task["state"], "repeat_summary": summarize(timings), "sample_origin": "kernel"}


def _multiple_processes() -> dict:
    coord = DistributedCoordinator(_limits())
    reply = coord.submit_process("proc-1", {"n": 16, "seed": 2})
    body = reply["payload"]
    if body.get("reversible", {}).get("value") is not True:
        raise RuntimeError("process worker did not reverse the mix")
    return {"node_id": body["node_id"], "backend": body["backend"]}


def _two_agents() -> dict:
    coord = DistributedCoordinator(
        {"distributed": {"tcp_enabled": True, "allowlist": ["127.0.0.1"], "read_timeout_s": 2, "max_retries": 1, "heartbeat_timeout_s": 5}}
    )
    coord.add_agent("alpha")
    coord.add_agent("beta")
    first = coord.submit_inprocess("left", {"n": 8, "seed": 3})
    coord.agents[0].stop()
    second = coord.submit_inprocess("right", {"n": 8, "seed": 4})
    tcp = coord.submit_tcp("loop", {"n": 8, "seed": 5})
    if first["result"]["node_id"] != "alpha" or second["result"]["node_id"] != "beta":
        raise RuntimeError("tasks were not split across the two agents")
    if tcp["payload"]["reversible"]["value"] is not True:
        raise RuntimeError("loopback task was not reversible")
    return {"first": first["node_id"], "second": second["node_id"], "tcp_backend": tcp["payload"]["backend"]}


def _node_stop() -> dict:
    coord = DistributedCoordinator(_limits())
    agent = coord.add_agent("gone")
    agent.stop()
    task = coord.submit_inprocess("after-stop", {"n": 4, "seed": 1})
    if task["state"] != "FAILED":
        raise RuntimeError("a stopped node accepted work")
    return {"state": task["state"], "error": task["error"]}


def _communication_timeout() -> dict:
    coord = DistributedCoordinator(_limits())
    try:
        coord.submit_process(
            "slow",
            {"n": 4, "seed": 1},
            timeout_s=0.3,
            argv=[sys.executable, "-c", "import time; time.sleep(30)"],
        )
    except TransportClosed as exc:
        return {"observed": "timeout", "error": str(exc)}
    raise RuntimeError("the silent process returned a message")


def _task_retry() -> dict:
    coord = DistributedCoordinator(_limits())
    coord.add_agent("a")
    coord.add_agent("b")
    coord.dispatcher.submit("again", {"n": 4, "seed": 1})
    first = coord.dispatcher.assign("again", coord.agents)
    first_node = first.node_id
    coord.agents[0].last_heartbeat = 0
    coord.agents[1].last_heartbeat = 100
    coord.recovery.sweep(coord.agents, now=10)
    task = coord.dispatcher.get("again")
    if task.state != "RETRYING" or first_node != "a":
        raise RuntimeError(f"retry did not stay unstarted: {task.state} from {first_node}")
    second = coord.dispatcher.assign("again", coord.agents)
    if second.node_id != "b" or coord.agents[0].completed_tasks != 0:
        raise RuntimeError("the unstarted task was executed or not moved")
    return {"from": first_node, "to": second.node_id, "executed": False}


def _duplicate_task_id() -> dict:
    from ultra_manager.distributed.dispatcher import DuplicateTask

    coord = DistributedCoordinator(_limits())
    coord.add_agent("only")
    coord.submit_inprocess("same", {"n": 4, "seed": 1})
    try:
        coord.submit_inprocess("same", {"n": 4, "seed": 1})
    except DuplicateTask:
        return {"executed": coord.agents[0].completed_tasks, "rejected": True}
    raise RuntimeError("duplicate task id was accepted")


def _mdo_candidates() -> dict:
    controller = AdaptiveController(_limits())
    cycle = controller.run({})
    ids = [item["candidate_id"] for item in cycle["candidates"]]
    if ids != ["queue", "memory", "compute", "network"]:
        raise RuntimeError(f"unexpected candidates {ids}")
    if any(item["expected_effect"]["value"] is not None for item in cycle["candidates"]):
        raise RuntimeError("a prediction was stored as a number")
    return {"candidate_ids": ids, "mode": cycle["mode"]}


def _candidate_validator() -> dict:
    limits = {
        "max_queue": 64,
        "memory_ceiling_bytes": 1024,
        "available_backends": ("reference",),
        "node_backends": ("reference",),
        "queue_depth": 0,
    }
    unknown = validate_changes({"exec": "os.system"}, limits)
    over = validate_changes({"memory_budget_bytes": 4096}, limits)
    ok = validate_changes({"queue_cap": 8, "kernel_backend": "reference"}, limits)
    if unknown["ok"] or over["ok"] or not ok["ok"]:
        raise RuntimeError("validator accepted a forbidden setting or rejected a safe one")
    return {"unknown": unknown["errors"], "over_budget": over["errors"], "accepted": ok["ok"]}


def _shadow_mode() -> dict:
    config = _limits()
    config["adaptive"] = dict(config["adaptive"])
    config["adaptive"]["mode"] = "shadow"
    controller = AdaptiveController(config)
    before = controller.configuration_hash()
    cycle = controller.run({}, n=32, repeats=5, seed=1)
    if controller.configuration_hash() != before:
        raise RuntimeError("shadow mode changed the live configuration")
    if not cycle["experiments"]:
        raise RuntimeError("shadow mode produced no experiment")
    return {
        "decisions": [item["decision"] for item in cycle["decisions"]],
        "configuration_hash": before,
        "duration_s": cycle["experiments"][0]["execution_duration_s"],
    }


def _controlled_apply() -> dict:
    config = _limits()
    config["adaptive"] = {
        "mode": "controlled_apply",
        "allow_controlled_apply": True,
        "min_repeats": 5,
        "max_regression_ratio": 1.5,
        "time_limit_s": 2,
    }
    controller = AdaptiveController(config)
    before = controller.configuration_hash()
    result = controller.apply_caller_sample(
        {"queue_cap": 8},
        {
            "baseline_s": [1.0, 1.0, 1.0, 1.0, 1.0],
            "candidate_s": [0.8, 0.8, 0.8, 0.8, 0.8],
            "correct": True,
            "within_memory": True,
            "duration_s": 0.2,
            "change_was_measured": True,
        },
    )
    if result["decision"] != "accept" or result["configuration_hash"] == before:
        raise RuntimeError("controlled apply did not record an accepted change")
    return {
        "decision": result["decision"],
        "sample_origin": "caller_supplied",
        "note": "not a kernel timing",
        "configuration_hash": result["configuration_hash"],
    }


def _rollback() -> dict:
    config = _limits()
    config["adaptive"] = {
        "mode": "controlled_apply",
        "allow_controlled_apply": True,
        "min_repeats": 5,
        "max_regression_ratio": 1.5,
        "time_limit_s": 2,
    }
    controller = AdaptiveController(config)
    before = controller.configuration_hash()
    controller.apply_caller_sample(
        {"queue_cap": 8},
        {
            "baseline_s": [1.0, 1.0, 1.0, 1.0, 1.0],
            "candidate_s": [0.8, 0.8, 0.8, 0.8, 0.8],
            "correct": True,
            "within_memory": True,
            "duration_s": 0.2,
            "change_was_measured": True,
        },
    )
    restored = controller.abort("post-apply correctness check failed")
    if restored["configuration_hash"] != before or controller.rollback.records[-1]["ok"] is not True:
        raise RuntimeError("rollback did not restore the saved configuration")
    return {"restored": True, "configuration_hash": restored["configuration_hash"]}


def _checkpoint_restore(work: Path) -> dict:
    payload = {
        "checkpoint_id": "bench-cp",
        "task_id": "bench-task",
        "node_id": "only",
        "configuration_hash": "bench-config",
        "kernel_backend": "reference",
        "execution_state": "completed",
        "input_hash": "bench-input",
        "result_hash": "bench-result",
        "timestamp": "2026-12-12T00:00:00.000000Z",
        "format_version": 2,
    }
    path = work / "checkpoint.json"
    save_task_checkpoint(path, payload)
    coord = DistributedCoordinator(_limits())
    loaded = coord.recovery.resume_checkpoint(path)
    if loaded["task_id"] != "bench-task" or loaded["execution_state"] != "completed":
        raise RuntimeError("checkpoint resume returned a different task")
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["sha256"] = "0" * 64
    path.write_text(json.dumps(tampered), encoding="utf-8")
    try:
        coord.recovery.resume_checkpoint(path)
    except Exception as exc:
        if "sha256" not in str(exc):
            raise
        return {"resumed": loaded["task_id"], "tamper": "rejected"}
    raise RuntimeError("tampered checkpoint was accepted")

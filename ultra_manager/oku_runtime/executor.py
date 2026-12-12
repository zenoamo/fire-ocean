"""Validate proposals, then run one reversible mix.

Validation does not change process state. ``apply`` is a separate call
and only accepts deltas that validation already allowed.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ultra_manager.mdo.delta import Proposal
from ultra_manager.oku_kernels.loader import KernelLoader
from ultra_manager.oku_kernels.reference.mix import (
    KernelInputError,
    forward as reference_forward,
    mismatched,
    random_state,
)
from ultra_manager.oku_runtime.backend import BackendSelector
from ultra_manager.oku_runtime.checkpoint import load_checkpoint, save_checkpoint
from ultra_manager.oku_runtime.memory import BudgetExceeded, MemoryBudget
from ultra_manager.oku_runtime.scheduler import DuplicateExecution, Scheduler

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is installed in this workspace
    psutil = None


class InputError(ValueError):
    """The task payload cannot be executed."""


def _sample_rss() -> dict:
    if psutil is None:
        return {"value": None, "kind": "unavailable", "unit": "bytes", "note": "psutil is not installed"}
    rss = int(psutil.Process().memory_info().rss)
    return {
        "value": rss,
        "kind": "measured",
        "unit": "bytes",
        "note": "process RSS sample, not an exact peak",
    }


def _cpu_seconds() -> float | None:
    if psutil is None:
        return None
    times = psutil.Process().cpu_times()
    return float(times.user + times.system)


def _rate(n: int, elapsed: float) -> dict:
    if elapsed == 0:
        return {"value": None, "kind": "derived", "unit": "elements/s", "derivation": "n / forward_s", "note": "elapsed time is zero"}
    return {"value": n / elapsed, "kind": "derived", "unit": "elements/s", "derivation": "n / forward_s"}


class Executor:
    def __init__(
        self,
        *,
        memory_budget_bytes: int,
        max_elements: int,
        kernel_order: list[str],
        max_queue: int,
        loader: KernelLoader | None = None,
    ) -> None:
        self.memory = MemoryBudget(memory_budget_bytes)
        self.max_elements = max_elements
        self.max_queue = max_queue
        self.loader = loader or KernelLoader()
        self.selector = BackendSelector(self.loader, kernel_order)
        self.scheduler = Scheduler()
        self.applied: list[dict] = []

    def validate(self, proposals: list[Proposal]) -> dict:
        available = {
            name for name, item in self.loader.probe().items() if item.available
        }
        accepted = []
        rejected = []
        for proposal in proposals:
            reasons: list[str] = []
            if proposal.mode != "proposal_only":
                reasons.append("mode must be proposal_only")
            if proposal.claimed_improvement is not None:
                reasons.append("a proposal must not claim a measured improvement")
            for delta in proposal.deltas:
                reasons.extend(self._check_delta(delta.name, delta.action, delta.value, available))
            record = proposal.to_dict()
            if reasons:
                rejected.append({"proposal_id": proposal.proposal_id, "reasons": reasons, "proposal": record})
            else:
                accepted.append({"proposal_id": proposal.proposal_id, "proposal": record})
        return {"accepted": accepted, "rejected": rejected, "applied": False}

    def _check_delta(self, name: str, action: str, value, available: set[str]) -> list[str]:
        if name == "network":
            if value is True or action == "enable_external":
                return ["external network is not allowed"]
            return []
        if name == "compute":
            if action == "hold" and (value in available or value is None):
                return []
            if action == "switch" and value not in available:
                return [f"backend {value} is unavailable"]
            if action not in ("hold", "switch"):
                return [f"unknown compute action {action}"]
            return []
        if name == "memory":
            if action in ("hold", "reject_growth"):
                if action == "reject_growth" and value != self.memory.ceiling_bytes:
                    return ["reject_growth must name the current budget ceiling"]
                return []
            if action == "set_budget":
                if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > self.memory.ceiling_bytes:
                    return ["memory budget is outside the configured ceiling"]
                return []
            return [f"unknown memory action {action}"]
        if name == "queue":
            if action == "hold":
                return []
            if action == "cap":
                if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > self.max_queue:
                    return ["queue cap is outside 1..max_queue"]
                return []
            return [f"unknown queue action {action}"]
        return [f"unknown delta {name}"]

    def apply(self, validation: dict, *, enabled: bool, on_queue_cap) -> dict:
        if not enabled:
            return {**validation, "applied": False}
        applied = []
        for item in validation["accepted"]:
            for delta in item["proposal"]["deltas"]:
                if delta["name"] == "queue" and delta["action"] == "cap":
                    on_queue_cap(int(delta["value"]))
                    applied.append(delta)
                elif delta["name"] == "memory" and delta["action"] == "set_budget":
                    self.memory.set_limit(int(delta["value"]))
                    applied.append(delta)
        self.applied.extend(applied)
        return {**validation, "applied": bool(applied), "applied_deltas": applied}

    def execute(
        self,
        *,
        task_id: str,
        n: int,
        seed: int,
        backend: str | None,
        check_reverse: bool,
        checkpoint_path: Path | None,
    ) -> dict:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InputError("n must be a positive integer")
        if n > self.max_elements:
            raise InputError(f"n {n} exceeds max_elements {self.max_elements}")
        estimated = self.memory.estimate_mix(n)
        self.memory.require(estimated)
        chosen = self.selector.choose(backend)
        kernel = self.loader.get(chosen)
        self.scheduler.begin(task_id)
        try:
            state_a, state_b = random_state(n, seed)
            original_a = state_a.copy()
            original_b = state_b.copy()
            ref_a = state_a.copy()
            ref_b = state_b.copy()
            reference_forward(ref_a, ref_b)
            rss_before = _sample_rss()
            cpu_before = _cpu_seconds()
            started = time.perf_counter()
            kernel.forward(state_a, state_b)
            forward_s = time.perf_counter() - started
            mismatch = mismatched(state_a, state_b, ref_a, ref_b)
            reverse_s = None
            restored = None
            if check_reverse:
                rev_started = time.perf_counter()
                kernel.reverse(state_a, state_b)
                reverse_s = time.perf_counter() - rev_started
                restored = bool(np.array_equal(state_a, original_a) and np.array_equal(state_b, original_b))
            cpu_after = _cpu_seconds()
            rss_after = _sample_rss()
            cpu_delta = None if cpu_before is None or cpu_after is None else cpu_after - cpu_before
            result = {
                "backend": chosen,
                "n": n,
                "seed": seed,
                "estimated_operand_bytes": {
                    "value": estimated,
                    "kind": "estimated",
                    "unit": "bytes",
                    "derivation": "n * 8 * 2",
                },
                "forward_s": {"value": forward_s, "kind": "measured", "unit": "seconds"},
                "reverse_s": None
                if reverse_s is None
                else {"value": reverse_s, "kind": "measured", "unit": "seconds"},
                "elements_per_s": _rate(n, forward_s),
                "numeric_mismatch_vs_reference": {"value": mismatch, "kind": "measured", "unit": "elements"},
                "reversible": None if restored is None else {"value": restored, "kind": "measured"},
                "process_cpu_time_s": {
                    "value": cpu_delta,
                    "kind": "measured" if cpu_delta is not None else "unavailable",
                    "unit": "seconds",
                    "note": "process user+system time across the call; a short call may record 0",
                },
                "rss_before": rss_before,
                "rss_after": rss_after,
            }
            if checkpoint_path is not None:
                saved = {
                    "task_id": task_id,
                    "backend": chosen,
                    "n": n,
                    "seed": seed,
                    "numeric_mismatch_vs_reference": mismatch,
                    "reversible": restored,
                }
                save_checkpoint(checkpoint_path, saved)
                result["checkpoint"] = str(checkpoint_path)
            return result
        finally:
            self.scheduler.end(task_id)

    def restore(self, path: Path) -> dict:
        return load_checkpoint(path)


def compare_backends(*, n: int = 8192, repeats: int = 5, seed: int = 0) -> dict:
    """Time each available backend on the same uint64 state.

    Unavailable backends are listed with a reason and no timings.
    """
    import statistics

    loader = KernelLoader()
    rows = []
    base_a, base_b = random_state(n, seed)
    cpu_note = "process user+system seconds across the timed repeats; a short run may be 0"
    for name, item in loader.probe().items():
        if not item.available:
            rows.append({"backend": name, "available": False, "reason": item.reason, "forward_s": None})
            continue
        kernel = loader.get(name)
        warm_a, warm_b = base_a.copy(), base_b.copy()
        kernel.forward(warm_a, warm_b)
        kernel.reverse(warm_a, warm_b)
        times: list[float] = []
        mismatch = 0
        reversible = False
        rss_before = _sample_rss()
        cpu_before = _cpu_seconds()
        for _ in range(repeats):
            state_a, state_b = base_a.copy(), base_b.copy()
            ref_a, ref_b = base_a.copy(), base_b.copy()
            reference_forward(ref_a, ref_b)
            started = time.perf_counter()
            kernel.forward(state_a, state_b)
            times.append(time.perf_counter() - started)
            mismatch = mismatched(state_a, state_b, ref_a, ref_b)
            kernel.reverse(state_a, state_b)
            reversible = bool(np.array_equal(state_a, base_a) and np.array_equal(state_b, base_b))
        cpu_after = _cpu_seconds()
        median = statistics.median(times)
        rows.append(
            {
                "backend": name,
                "available": True,
                "reason": None,
                "n": n,
                "repeats": repeats,
                "seed": seed,
                "forward_s": times,
                "median_forward_s": {"value": median, "kind": "measured", "unit": "seconds"},
                "elements_per_s": _rate(n, median),
                "numeric_mismatch_vs_reference": {"value": mismatch, "kind": "measured", "unit": "elements"},
                "reversible": {"value": reversible, "kind": "measured"},
                "process_cpu_time_s": {
                    "value": None if cpu_before is None or cpu_after is None else cpu_after - cpu_before,
                    "kind": "measured" if cpu_before is not None else "unavailable",
                    "unit": "seconds",
                    "note": cpu_note,
                },
                "rss_before": rss_before,
                "rss_after": _sample_rss(),
            }
        )
    return {"n": n, "repeats": repeats, "seed": seed, "backends": rows}

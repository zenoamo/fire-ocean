"""Observe, propose, validate, and optionally apply.

The default mode only records proposals. Shadow mode runs an isolated
reference mix and does not change the live configuration. Controlled
apply requires ``allow_controlled_apply``.
"""

from __future__ import annotations

import copy

from ultra_manager.adaptive.candidate import Candidate
from ultra_manager.adaptive.decision import decision_record
from ultra_manager.adaptive.experiment import run_pair
from ultra_manager.adaptive.history import History
from ultra_manager.adaptive.policy import judge
from ultra_manager.adaptive.rollback import RollbackError, RollbackManager
from ultra_manager.adaptive.validator import validate_changes
from ultra_manager.mdo.engine import MDOEngine
from ultra_manager.oku_runtime.identity import configuration_hash


MODES = ("proposal_only", "validate_only", "shadow", "controlled_apply")


class AdaptiveError(RuntimeError):
    """The adaptive cycle cannot continue."""


class AdaptiveController:
    def __init__(self, config: dict) -> None:
        adaptive = config.get("adaptive") if isinstance(config.get("adaptive"), dict) else {}
        mode = adaptive.get("mode", "proposal_only")
        if mode not in MODES:
            raise AdaptiveError(f"unknown adaptive mode {mode}")
        self.mode = mode
        self.allow_controlled_apply = bool(adaptive.get("allow_controlled_apply", False))
        if self.mode == "controlled_apply" and not self.allow_controlled_apply:
            raise AdaptiveError("controlled_apply requires allow_controlled_apply")
        self.min_repeats = int(adaptive.get("min_repeats", 5))
        self.max_regression_ratio = float(adaptive.get("max_regression_ratio", 1.5))
        self.time_limit_s = float(adaptive.get("time_limit_s", 2.0))
        self.engine = MDOEngine()
        self.live = {
            "queue_cap": int(config["max_queue"]),
            "memory_budget_bytes": int(config["memory_budget_bytes"]),
            "kernel_backend": "reference",
            "external_network": False,
        }
        self.limits = {
            "max_queue": int(config["max_queue"]),
            "memory_ceiling_bytes": int(config["memory_budget_bytes"]),
            "available_backends": ("reference",),
            "node_backends": ("reference",),
            "queue_depth": 0,
        }
        self.history = History()
        self.rollback = RollbackManager()
        self.versions: list[dict] = []
        self._remember("initial")
        self.accepted_count = 0
        self.rollback_count = 0
        self.last_verdict: dict | None = None

    def configuration_hash(self) -> str:
        return configuration_hash(self.live)

    def run(
        self,
        snapshot: dict,
        *,
        n: int = 64,
        repeats: int = 5,
        seed: int = 0,
        queue_depth: int = 0,
        node_backends: tuple[str, ...] = ("reference",),
    ) -> dict:
        self._ensure_running()
        self.limits["queue_depth"] = queue_depth
        self.limits["node_backends"] = node_backends
        before = self.configuration_hash()
        proposals = self.engine.propose(snapshot)
        candidates = [Candidate(proposal, limits=self.limits) for proposal in proposals]
        if self.mode == "proposal_only":
            cycle = self._cycle(candidates, experiments=[], decisions=[])
            return cycle
        for candidate in candidates:
            result = validate_changes(candidate.proposed_changes, self.limits)
            candidate.validation_errors = result["errors"]
            candidate.validation_status = "valid" if result["ok"] else "rejected"
        if self.mode == "validate_only":
            return self._cycle(candidates, experiments=[], decisions=[])
        experiments = []
        decisions = []
        for candidate in candidates:
            if candidate.validation_status != "valid":
                continue
            isolated = dict(self.live)
            isolated.update(candidate.proposed_changes)
            experiment = run_pair(self.live, isolated, n=n, repeats=repeats, seed=seed)
            verdict = judge(
                experiment,
                min_repeats=self.min_repeats,
                max_regression_ratio=self.max_regression_ratio,
                time_limit_s=self.time_limit_s,
            )
            candidate.measured_effect = {
                "kind": "measured",
                "value": None if verdict["measured_improvement"] is None else verdict["measured_improvement"]["value"],
                "unit": "seconds",
                "note": "reference-mix timing difference; not evidence for untuned settings",
                "sample_origin": "kernel",
            }
            record = decision_record(candidate.candidate_id, verdict, _public_experiment(experiment))
            experiments.append(record["experiment"])
            decisions.append(record)
            self.last_verdict = verdict
            if self.mode == "controlled_apply" and verdict["decision"] == "accept":
                self._apply(isolated, "accepted " + candidate.candidate_id)
                self.accepted_count += 1
        cycle = self._cycle(candidates, experiments=experiments, decisions=decisions)
        if self.mode == "shadow" and self.configuration_hash() != before:
            raise AdaptiveError("shadow mode changed the live configuration")
        return cycle

    def apply_caller_sample(self, changes: dict, sample: dict) -> dict:
        """Apply only when the caller supplies an explicit measured sample.

        The sample is not a kernel timing. ``sample_origin`` stays
        ``caller_supplied``.
        """
        self._ensure_running()
        if self.mode != "controlled_apply" or not self.allow_controlled_apply:
            raise AdaptiveError("controlled apply is not enabled")
        result = validate_changes(changes, self.limits)
        if not result["ok"]:
            return {"decision": "reject", "reasons": result["errors"], "applied": False}
        supplied = dict(sample)
        supplied["sample_origin"] = "kernel" if sample.get("change_was_measured") else "caller_supplied"
        verdict = judge(
            supplied,
            min_repeats=self.min_repeats,
            max_regression_ratio=self.max_regression_ratio,
            time_limit_s=self.time_limit_s,
        )
        verdict["baseline_performance"]["sample_origin"] = "caller_supplied"
        verdict["candidate_performance"]["sample_origin"] = "caller_supplied"
        verdict["note"] = "caller-supplied samples; not a kernel timing"
        applied = False
        if verdict["decision"] == "accept":
            updated = dict(self.live)
            updated.update(changes)
            self._apply(updated, "caller sample")
            self.accepted_count += 1
            applied = True
        self.last_verdict = verdict
        self.history.add({"mode": self.mode, "decision": verdict["decision"], "applied": applied, "origin": "caller_supplied"})
        return {"decision": verdict["decision"], "reasons": verdict["reasons"], "applied": applied, "configuration_hash": self.configuration_hash(), "verdict": verdict}

    def abort(self, reason: str) -> dict:
        self._ensure_running()
        try:
            restored = self.rollback.restore()
        except RollbackError as exc:
            self.rollback_count = self.rollback.count
            raise AdaptiveError(str(exc)) from exc
        self.live = restored
        self.rollback_count = self.rollback.count
        self._remember("rollback: " + reason)
        record = {"ok": True, "reason": reason, "configuration_hash": self.configuration_hash()}
        self.history.add({"mode": self.mode, "rollback": record})
        return record

    def _apply(self, document: dict, reason: str) -> None:
        self.rollback.save(self.live)
        self.live = copy.deepcopy(document)
        self._remember(reason)

    def _remember(self, reason: str) -> None:
        self.versions.append({"reason": reason, "configuration_hash": self.configuration_hash(), "document": copy.deepcopy(self.live)})

    def _ensure_running(self) -> None:
        if self.rollback.halted:
            raise AdaptiveError("rollback failed earlier; processing is stopped")

    def _cycle(self, candidates: list[Candidate], *, experiments: list, decisions: list) -> dict:
        validated = sum(1 for item in candidates if item.validation_status == "valid")
        rejected = sum(1 for item in candidates if item.validation_status == "rejected")
        cycle = {
            "mode": self.mode,
            "configuration_hash": self.configuration_hash(),
            "candidates": [item.to_dict() for item in candidates],
            "candidate_count": len(candidates),
            "validated_count": validated,
            "rejected_count": rejected,
            "accepted_count": self.accepted_count,
            "rollback_count": self.rollback.count,
            "experiments": experiments,
            "decisions": decisions,
            "versions": [{"reason": item["reason"], "configuration_hash": item["configuration_hash"]} for item in self.versions],
        }
        self.history.add({key: cycle[key] for key in ("mode", "configuration_hash", "candidate_count", "validated_count", "rejected_count", "accepted_count", "rollback_count")})
        return cycle


def _public_experiment(experiment: dict) -> dict:
    return {
        "baseline_configuration": experiment["baseline_configuration"],
        "candidate_configuration": experiment["candidate_configuration"],
        "baseline_metrics": {
            "forward_s": {"values": experiment["baseline_s"], "kind": "measured", "unit": "seconds"},
        },
        "candidate_metrics": {
            "forward_s": {"values": experiment["candidate_s"], "kind": "measured", "unit": "seconds"},
        },
        "resource_usage": experiment["resource_usage"],
        "correctness_checks": experiment["correctness_checks"],
        "execution_duration_s": experiment["execution_duration_s"],
        "scope": experiment["scope"],
    }

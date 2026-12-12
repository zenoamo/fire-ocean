"""Causal hypotheses stay hypotheses until an experiment is recorded separately."""

from __future__ import annotations

from ultra_manager.perception.records import GraphError, Uncertainty


ALLOWED_STATUS = {
    "correlation_only",
    "temporal_precedence_only",
    "not_identified",
    "source_reports_experiment",
    "experimentally_supported",
    "refuted",
}


class CausalStore:
    def __init__(self) -> None:
        self.hypotheses: dict[str, dict] = {}

    def add(self, hypothesis: dict) -> dict:
        status = hypothesis.get("validation_status")
        if status not in ALLOWED_STATUS:
            raise GraphError("causal", f"unknown validation status {status}")
        if status == "experimentally_supported" and not hypothesis.get("experiment_ids"):
            raise GraphError("causal", "experimental support requires experiment ids")
        if hypothesis.get("causal_claim") is True and status != "experimentally_supported":
            raise GraphError("causal", "a causal claim requires experimental support")
        stored = dict(hypothesis)
        stored["uncertainty"] = Uncertainty.HYPOTHESIS.value
        stored["causal_claim"] = status == "experimentally_supported"
        self.hypotheses[stored["hypothesis_id"]] = stored
        return stored

    def refute(self, hypothesis_id: str, evidence_id: str) -> dict:
        item = self.hypotheses[hypothesis_id]
        item["contradicting_evidence"] = [*item.get("contradicting_evidence", []), evidence_id]
        item["validation_status"] = "refuted"
        item["causal_claim"] = False
        return item

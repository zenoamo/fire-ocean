"""One MDO proposal wrapped as a candidate.

``expected_effect`` is a prediction slot. This package does not fill it
with a number, because no predictive model is shipped.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ultra_manager.mdo.delta import Proposal


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Candidate:
    def __init__(self, proposal: Proposal, *, limits: dict) -> None:
        self.candidate_id = proposal.proposal_id
        self.source_metrics = [item.to_dict() for item in proposal.inputs]
        self.proposed_changes = changes_from_proposal(proposal)
        self.interaction_terms = [item.to_dict() for item in proposal.interactions]
        self.rationale = proposal.rationale
        self.expected_effect = {
            "kind": "predicted",
            "value": None,
            "note": "no quantitative prediction is produced; this is not a measurement",
        }
        self.constraints = {
            "max_queue": limits["max_queue"],
            "memory_ceiling_bytes": limits["memory_ceiling_bytes"],
            "available_backends": list(limits["available_backends"]),
        }
        self.creation_timestamp = utc_now()
        self.validation_status = "not_run"
        self.validation_errors: list[str] = []
        self.measured_effect = None

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "source_metrics": self.source_metrics,
            "proposed_changes": self.proposed_changes,
            "interaction_terms": self.interaction_terms,
            "rationale": self.rationale,
            "expected_effect": self.expected_effect,
            "constraints": self.constraints,
            "creation_timestamp": self.creation_timestamp,
            "validation_status": self.validation_status,
            "validation_errors": list(self.validation_errors),
            "measured_effect": self.measured_effect,
        }


def changes_from_proposal(proposal: Proposal) -> dict:
    if len(proposal.deltas) != 1:
        return {}
    delta = proposal.deltas[0]
    if delta.name == "queue" and delta.action == "cap" and isinstance(delta.value, int) and not isinstance(delta.value, bool):
        return {"queue_cap": delta.value}
    if delta.name == "memory" and delta.action == "reject_growth" and isinstance(delta.value, int) and not isinstance(delta.value, bool):
        return {"memory_budget_bytes": delta.value}
    if delta.name == "compute" and delta.action == "hold" and isinstance(delta.value, str):
        return {"kernel_backend": delta.value}
    if delta.name == "network" and delta.action == "hold" and delta.value is False:
        return {"external_network": False}
    return {}

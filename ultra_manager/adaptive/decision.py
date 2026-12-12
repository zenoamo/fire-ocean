"""A stored comparison. The decision is accept, reject, or hold."""

from __future__ import annotations


def decision_record(candidate_id: str, verdict: dict, experiment: dict | None) -> dict:
    return {
        "candidate_id": candidate_id,
        "decision": verdict["decision"],
        "reasons": list(verdict["reasons"]),
        "expected_effect_is_prediction": True,
        "experiment": experiment,
        "verdict": verdict,
    }

"""Proposal-only deltas. No runtime object is attached to the engine."""

from __future__ import annotations

import pytest

from ultra_manager.mdo.engine import MDOEngine
from ultra_manager.mdo.policies import load_policies


def _snapshot(**overrides) -> dict:
    base = {
        "queue_depth": {"value": 1, "kind": "measured", "unit": "tasks"},
        "message_count": {"value": 2, "kind": "measured", "unit": "messages"},
        "message_bytes": {"value": 40, "kind": "measured", "unit": "bytes"},
        "error_count": {"value": 0, "kind": "measured", "unit": "errors"},
        "rss_bytes": {"value": None, "kind": "unavailable", "unit": "bytes"},
        "memory_budget_bytes": {"value": 1000, "kind": "configured", "unit": "bytes"},
        "last_forward_s": {"value": None, "kind": "unavailable", "unit": "seconds"},
    }
    base.update(overrides)
    return base


def test_proposals_cite_inputs_and_do_not_claim_a_speedup():
    engine = MDOEngine()
    assert not hasattr(engine, "runtime")
    proposals = engine.propose(_snapshot())
    assert [item.proposal_id for item in proposals] == ["queue", "memory", "compute", "network"]
    for proposal in proposals:
        assert proposal.mode == "proposal_only"
        assert proposal.claimed_improvement is None
        assert proposal.inputs
        assert "not a measured improvement" in proposal.rationale
        assert any(metric.kind == "measured" for metric in proposal.inputs)
    codes = {item.code for item in proposals[0].interactions}
    assert "memory_measurement_absent" in codes
    assert "messages_co_observed_with_queue" in codes


def test_high_queue_depth_proposes_a_cap_without_applying_it():
    proposals = MDOEngine().propose(_snapshot(**{
        "queue_depth": {"value": 20, "kind": "measured", "unit": "tasks"},
        "rss_bytes": {"value": 900, "kind": "measured", "unit": "bytes"},
    }))
    queue = next(item for item in proposals if item.proposal_id == "queue")
    memory = next(item for item in proposals if item.proposal_id == "memory")
    assert queue.deltas[0].action == "cap"
    assert queue.deltas[0].value == 8
    assert memory.deltas[0].action == "reject_growth"
    codes = {item.code for item in queue.interactions}
    assert "queue_with_memory_pressure" in codes


def test_policy_refuses_an_external_network_flag():
    with pytest.raises(ValueError, match="external"):
        load_policies({"network": {"external": True}})

"""Audits keep competitors and do not rewrite the acceptance gate."""

from __future__ import annotations

from fire_ocean.evidence_trace import inferred_cycles, summarize_graph
from fire_ocean.graph import RelationGraph, Triple
from fire_ocean.heldout_families import make_cycle_world
from fire_ocean.hypothesis_audit import (
    CONTRADICTED,
    UNIDENTIFIED,
    audit_hypotheses,
    ablation_on_split,
)
from fire_ocean.limit_diagnosis import TRAIN_CONSISTENCY
from fire_ocean.memory_reversibility import EXACT_MATCH, roundtrip
from fire_ocean.reasoning_log import ReasoningLog
from fire_ocean.representation_holdout import random_split
from fire_ocean.structure_search import SearchConfig


def test_training_bar_and_gate_defaults_are_unchanged():
    assert TRAIN_CONSISTENCY == 0.999
    config = SearchConfig()
    assert config.min_conditional == 1.0
    assert config.min_coverage == 0.5
    assert config.margin == 0.05
    assert config.min_answered == 3


def test_audit_does_not_emit_supported_or_discover_a_rule():
    world = make_cycle_world(1, n=4)
    train, held = random_split(world.task, seed=1, train_fraction=0.5)
    result = audit_hypotheses(train, held, world.entities, seed=1)
    assert result.status == "measured"
    assert result.supported_emitted is False
    assert result.discovered_rules == ()
    assert result.commitment == "withheld"
    assert result.audit_status in {
        UNIDENTIFIED, "INSUFFICIENT_EVIDENCE", "UNKNOWN", CONTRADICTED}
    assert all(item.fetched is False for item in result.proposals)
    names = [item.family for item in result.views]
    assert "lookup" in names
    lookup = next(item for item in result.views if item.family == "lookup")
    assert lookup.train_consistency == 1.0
    assert lookup.train_perfect_heldout_below_bar is True


def test_conflicting_observation_is_not_insufficient_evidence():
    world = make_cycle_world(2, n=4)
    train = list(world.task[:4])
    rival = "not-" + train[0].obj
    train.append(Triple(train[0].subject, train[0].relation, rival))
    held = list(world.task[4:])
    result = audit_hypotheses(train, held, world.entities, seed=2)
    assert result.audit_status == CONTRADICTED
    assert result.observation_conflicts
    assert result.discovered_rules == ()


def test_refuted_view_stays_in_the_record_and_the_log():
    world = make_cycle_world(3, n=4)
    train, held = random_split(world.task, seed=3, train_fraction=0.5)
    result = audit_hypotheses(train, held, world.entities, seed=3)
    log = ReasoningLog()
    index = log.append("audit", result.as_dict())
    missed = [item for item in result.views
              if (item.contradiction_count or 0) > 0]
    if missed:
        log.mark(index, "CONTRADICTED")
    assert len(log.records) == 1
    assert log.search(kind="audit")[0]["payload"]["discovered_rules"] == []
    assert log.compare(0, 0)["left_retained"] is True


def test_duplicate_observations_do_not_increase_unique_support():
    graph = RelationGraph()
    graph.add_triple("a", "r", "b")
    graph.add_triple("a", "r", "b")
    summary = summarize_graph(graph)
    assert summary["unique_edges"] == 1
    assert summary["observation_log_entries"] == 2
    assert summary["duplicate_log_entries"] == 1
    assert summary["causal_claim"] is False


def test_inferred_cycle_is_recorded_and_not_deleted():
    graph = RelationGraph()
    graph.add_triple("a", "r", "b", inferred=True)
    graph.add_triple("b", "r", "a", inferred=True)
    cycles = inferred_cycles(graph)
    assert cycles
    summary = summarize_graph(graph)
    assert summary["inferred_cycle_count"] >= 1
    assert summary["self_support_count"] >= 1
    assert len(graph) == 2


def test_reservoir_roundtrip_does_not_read_a_hypothesis_score():
    verdict = roundtrip(seed=0, steps=3, n_per_block=4)
    assert verdict["verdict"] == EXACT_MATCH
    assert verdict["float_tolerance_used"] is False
    assert verdict["features_used"] is False
    assert verdict["hypothesis_score_used"] is False


def test_ablation_keeps_discovered_rules_empty():
    world = make_cycle_world(4, n=4)
    train, held = random_split(world.task, seed=4, train_fraction=0.5)
    report = ablation_on_split(train, held, world.entities, seed=4)
    assert report["discovered_rules"] == []
    disabled = {row["disabled"] for row in report["rows"]}
    assert disabled == {
        "competitors", "complexity", "refutation",
        "active_observation", "structure_search", "rcs",
    }
    rcs = next(row for row in report["rows"] if row["disabled"] == "rcs")
    assert rcs["graph_trace_present"] is False
    assert all(row["discovered_rules"] == [] for row in report["rows"])

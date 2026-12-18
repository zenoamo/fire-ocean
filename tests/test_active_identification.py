"""Prediction freeze and synthetic observation stay outside the gate."""

from __future__ import annotations

from fire_ocean.active_identification import (
    EXECUTED,
    MATCH,
    MISMATCH,
    PROPOSED,
    SyntheticOracle,
    duplicate_attempt,
    run_identification,
    search_discriminating_queries,
)
from fire_ocean.graph import Triple
from fire_ocean.heldout_families import make_cycle_world
from fire_ocean.limit_diagnosis import TRAIN_CONSISTENCY, WORD_LENGTH
from fire_ocean.memory_reversibility import EXACT_MATCH, roundtrip
from fire_ocean.prediction_ledger import PredictionLedger
from fire_ocean.representation_holdout import random_split
from fire_ocean.structure_search import SearchConfig


def test_frozen_prediction_is_not_rewritten():
    ledger = PredictionLedger()
    prediction_id = ledger.freeze(
        experiment_id="exp",
        candidate_id="q:a:r",
        hypothesis_id="lookup:train-edges",
        predicted_outcome="b",
        hypothesis_version="v1",
        training_data_hash="abc",
        observation_conditions={"subject": "a", "relation": "r"},
        random_seed=1,
    )
    new_id = ledger.supersede(
        prediction_id, predicted_outcome="c", hypothesis_version="v2")
    assert new_id != prediction_id
    assert ledger.get(prediction_id)["predicted_outcome"] == "b"
    assert ledger.get(prediction_id)["hypothesis_version"] == "v1"
    assert ledger.get(new_id)["predicted_outcome"] == "c"
    assert ledger.get(new_id)["supersedes"] == prediction_id


def test_version_change_keeps_the_old_prediction():
    ledger = PredictionLedger()
    first = ledger.freeze(
        experiment_id="exp", candidate_id="q:a:r", hypothesis_id="translation:6",
        predicted_outcome="x", hypothesis_version="h1", training_data_hash="h",
        observation_conditions={"subject": "a", "relation": "r"}, random_seed=0)
    second = ledger.supersede(
        first, predicted_outcome="y", hypothesis_version="h2")
    assert ledger.get(first)["hypothesis_version"] == "h1"
    assert ledger.get(second)["hypothesis_version"] == "h2"
    assert len(ledger.records) == 2


def test_search_does_not_take_held_out_objects():
    def left(_subject: str, _relation: str):
        return "a"

    def right(subject: str, relation: str):
        return "b" if relation == "hidden" else "a"

    found, truncated = search_discriminating_queries(
        [("h:a", left), ("h:b", right)],
        ["e"], ["seen", "hidden"], {("e", "seen")})
    assert truncated is False
    assert [item["relation"] for item in found] == ["hidden"]
    assert "held-secret" not in repr(found)


def test_unexecuted_candidate_is_not_marked_executed():
    world = make_cycle_world(1, n=4)
    train, held = random_split(world.task, seed=1, train_fraction=0.5)
    result = run_identification(
        train, world.entities, seed=1, experiment_id="hold",
        oracle=SyntheticOracle(world.task), held=held,
        flags=_flags(observation_execution=False))
    assert result["metrics"]["executed_query_count"] == 0
    assert all(item["state"] == PROPOSED for item in result["candidates"])
    assert all(item["outcome"] is None for item in result["candidates"])


def test_duplicate_execution_is_cancelled():
    original = {"candidate_id": "q:a:r", "state": EXECUTED, "outcome": "b"}
    repeat = duplicate_attempt(original)
    assert original["state"] == EXECUTED
    assert original["outcome"] == "b"
    assert repeat["state"] == "CANCELLED"
    assert repeat["duplicate"] is True
    assert repeat["outcome"] is None


def test_predictors_that_disagree_are_detected():
    found, _truncated = search_discriminating_queries(
        [("h:a", lambda s, r: "a"), ("h:b", lambda s, r: "b")],
        ["e"], ["r"], set())
    assert found[0]["separated_pairs"] == (("h:a", "h:b"),)


def test_match_and_mismatch_are_recorded_from_frozen_predictions():
    world = make_cycle_world(2, n=4)
    train, held = random_split(world.task, seed=2, train_fraction=0.5)
    result = run_identification(
        train, world.entities, seed=2, experiment_id="cycle-2",
        oracle=SyntheticOracle(world.task), held=held, execute_limit=4)
    verdicts = {item["verdict"] for item in result["comparisons"]}
    assert MATCH in verdicts or MISMATCH in verdicts
    for item in result["comparisons"]:
        if item["verdict"] == MATCH:
            assert item["predicted"] == item["observed"]
        if item["verdict"] == MISMATCH:
            assert item["predicted"] != item["observed"]
    assert all(item["source"] in {None, "synthetic"} for item in result["candidates"])


def test_reevaluation_is_appended_and_does_not_accept():
    world = make_cycle_world(3, n=4)
    train, held = random_split(world.task, seed=3, train_fraction=0.5)
    result = run_identification(
        train, world.entities, seed=3, experiment_id="cycle-3",
        oracle=SyntheticOracle(world.task), held=held)
    assert result["state_history"]
    change = result["state_history"][0]
    assert change["before_state"] == result["audit_status"]
    assert change["after_state"] != "SUPPORTED"
    assert change["model_version"] == "active-identification-v1"
    assert result["metrics"]["unsupported_acceptance_count"] == 0
    assert result["discovered_rules"] == []
    assert result["supported_emitted"] is False


def test_held_relation_is_not_a_candidate_source():
    train = [
        Triple("a", "seen", "b"),
        Triple("b", "seen", "a"),
        Triple("c", "seen", "a"),
    ]
    held = [Triple("a", "secret", "held-object")]
    result = run_identification(
        train, ["a", "b", "c"], seed=0, experiment_id="leak",
        held=held, oracle=SyntheticOracle(train + held),
        flags=_flags(observation_execution=False))
    relations = {item["conditions"]["relation"] for item in result["candidates"]}
    assert "secret" not in relations
    assert all("held-object" not in repr(item["predictions"])
               for item in result["candidates"])


def test_identifiability_codes_are_not_collapsed():
    from fire_ocean.active_identification import (
        COMPUTATION_LIMIT,
        HYPOTHESIS_CLASS_LIMITATION,
        INSUFFICIENT_OBSERVATIONS,
        NO_DISCRIMINATING_QUERY_FOUND,
        OBSERVATION_EQUIVALENT,
        PREDICTION_EQUIVALENT,
        UNKNOWN_IDENTIFIABILITY,
        _codes,
    )
    combined = {item["code"] for item in _codes(
        n_observed=1, n_grid=4, equivalent=2, declared_clearing=0,
        best_declared=0.5, observation_disagreements=0, unused=3,
        discriminating=0, truncated=True)}
    assert combined == {
        INSUFFICIENT_OBSERVATIONS,
        OBSERVATION_EQUIVALENT,
        PREDICTION_EQUIVALENT,
        HYPOTHESIS_CLASS_LIMITATION,
        NO_DISCRIMINATING_QUERY_FOUND,
        COMPUTATION_LIMIT,
    }
    unknown = _codes(
        n_observed=4, n_grid=4, equivalent=2, declared_clearing=1,
        best_declared=1.0, observation_disagreements=1, unused=0,
        discriminating=1, truncated=False)
    assert [item["code"] for item in unknown] == [UNKNOWN_IDENTIFIABILITY]
    assert unknown[0]["evidence"]["observation_disagreements"] == 1


def test_gate_word_length_and_reservoir_stay_put():
    assert TRAIN_CONSISTENCY == 0.999
    assert WORD_LENGTH == 3
    config = SearchConfig()
    assert config.min_conditional == 1.0
    assert roundtrip(seed=0, steps=3, n_per_block=4)["verdict"] == EXACT_MATCH


def _flags(**changes):
    from fire_ocean.active_identification import IdentificationFlags
    return IdentificationFlags(**changes)

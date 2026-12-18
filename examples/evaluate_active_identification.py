"""Synthetic identification on seeds 400–403.

The execution budget is 4 queries per split. It was fixed before
the run. Held-out objects are scored after candidates are ranked.
The oracle is the synthetic world, not an external corpus.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from fire_ocean.active_identification import (
    IdentificationFlags,
    SyntheticOracle,
    run_identification,
)
from fire_ocean.heldout_families import (
    make_bitflip_world,
    make_cycle_world,
    make_random_maps,
    make_reflection_world,
    make_torus_world,
)
from fire_ocean.memory_reversibility import roundtrip
from fire_ocean.representation_holdout import random_split


SEEDS = (400, 401, 402, 403)
EXECUTE_LIMIT = 4


def _worlds(seed: int):
    return [
        ("cycle", make_cycle_world(seed, n=6)),
        ("bitflip", make_bitflip_world(seed, dim=2)),
        ("torus", make_torus_world(seed, width=2, height=2)),
        ("reflection", make_reflection_world(seed, n=6)),
        ("random_maps", make_random_maps(seed, n=6, n_relations=2)),
    ]


def _relation_split(world):
    relation = sorted(world.relations)[0]
    train = [item for item in world.task if item.relation != relation]
    held = [item for item in world.task if item.relation == relation]
    return train, held


def _row(world, seed: int, split: str, train, held, flags=None):
    result = run_identification(
        train, world.entities, seed=seed,
        experiment_id=f"{world.family}-{split}-{seed}",
        oracle=SyntheticOracle(world.task),
        held=held, execute_limit=EXECUTE_LIMIT, flags=flags)
    result["world"] = world.family
    result["split"] = split
    return result


def _quality(rows: list[dict]) -> dict:
    """Candidate bias is counted from frozen predictions, not from outcomes."""
    favored: Counter = Counter()
    relations = Counter()
    repeated = 0
    proposed = 0
    all_abstain = 0
    for row in rows:
        proposed += len(row["candidates"])
        repeated += sum(1 for item in row["candidates"] if item["duplicate"])
        for candidate in row["candidates"]:
            relations[candidate["conditions"]["relation"]] += 1
            values = [item["prediction"] for item in candidate["predictions"]]
            if values and all(value is None for value in values):
                all_abstain += 1
        by_query: dict[str, list] = {}
        for item in row["comparisons"]:
            if item["verdict"] in {"MATCH", "MISMATCH"}:
                by_query.setdefault(item["candidate_id"], []).append(item)
        for group in by_query.values():
            matched = [item["hypothesis_id"] for item in group if item["verdict"] == "MATCH"]
            missed = [item["hypothesis_id"] for item in group if item["verdict"] == "MISMATCH"]
            if len(matched) == 1 and missed:
                favored[matched[0]] += 1
    return {
        "proposed": proposed,
        "duplicate_candidates": repeated,
        "queries_where_every_prediction_abstains": all_abstain,
        "match_wins_by_hypothesis": dict(favored),
        "candidate_relations": dict(relations),
        "non_null_predictions_by_hypothesis": dict(_prediction_mass(rows)),
    }


def _prediction_mass(rows: list[dict]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        for candidate in row["candidates"]:
            for item in candidate["predictions"]:
                if item["prediction"] is not None:
                    counts[item["hypothesis_id"]] += 1
    return counts


def _pooled(rows: list[dict]) -> dict:
    match = mismatch = abstained = 0
    identifiable = 0
    for row in rows:
        identifiable += sum(1 for pair in row["pairs"] if pair["identifiable"])
        for item in row["comparisons"]:
            if item["verdict"] == "MATCH":
                match += 1
            elif item["verdict"] == "MISMATCH":
                mismatch += 1
            elif item["verdict"] == "NOT_APPLICABLE":
                abstained += 1
    decided = match + mismatch
    observed = decided + abstained
    return {
        "match": match,
        "mismatch": mismatch,
        "not_applicable": abstained,
        "prediction_accuracy": None if decided == 0 else match / decided,
        "prediction_coverage": None if observed == 0 else decided / observed,
        "identifiable_pairs": identifiable,
        "reproduced_separations": sum(
            row["metrics"]["identifiability_improvement"] for row in rows),
        "separation_rate": None if identifiable == 0 else sum(
            row["metrics"]["identifiability_improvement"] for row in rows) / identifiable,
        "accuracy_defined_on_rows": sum(
            row["metrics"]["prediction_accuracy"] is not None for row in rows),
    }


def _mean(values) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def main() -> None:
    rows = []
    for seed in SEEDS:
        for _name, world in _worlds(seed):
            train, held = random_split(world.task, seed, 0.5)
            rows.append(_row(world, seed, "random", train, held))
            train, held = _relation_split(world)
            rows.append(_row(world, seed, "relation", train, held))
    cycle = make_cycle_world(400, n=6)
    train, held = random_split(cycle.task, 400, 0.5)
    ablation = []
    for label, changes in (
        ("active_identification", {"active_identification": False}),
        ("pair_comparison", {"pair_comparison": False}),
        ("candidate_ranking", {"candidate_ranking": False}),
        ("prediction_freezing", {"prediction_freezing": False}),
        ("observation_execution", {"observation_execution": False}),
        ("evidence_reevaluation", {"evidence_reevaluation": False}),
    ):
        result = _row(cycle, 400, "random", train, held, IdentificationFlags(**changes))
        ablation.append({
            "disabled": label,
            "proposed": result["metrics"]["proposed_query_count"],
            "executed": result["metrics"]["executed_query_count"],
            "improvement": result["metrics"]["identifiability_improvement"],
            "history": len(result["state_history"]),
            "pair_count": len(result["pairs"]),
            "discovered_rules": result["discovered_rules"],
            "supported_emitted": result["supported_emitted"],
        })
    measured = [row for row in rows if row["status"] == "measured"]
    summary = {
        "rows": len(rows),
        "measured": len(measured),
        "execute_limit": EXECUTE_LIMIT,
        "seeds": list(SEEDS),
        "proposed": sum(row["metrics"]["proposed_query_count"] for row in measured),
        "executed": sum(row["metrics"]["executed_query_count"] for row in measured),
        "failed": sum(row["metrics"]["failed_query_count"] for row in measured),
        "discriminating": sum(row["metrics"]["discriminating_query_count"] for row in measured),
        "improvement_reproduced": sum(
            row["metrics"]["identifiability_improvement"] for row in measured),
        "improvement_once": sum(
            row["metrics"]["identifiability_improvement_once"] for row in measured),
        "accuracy_row_mean": _mean(row["metrics"]["prediction_accuracy"] for row in measured),
        "coverage_row_mean": _mean(row["metrics"]["prediction_coverage"] for row in measured),
        "pooled": _pooled(measured),
        "unsupported_acceptance": sum(
            row["metrics"]["unsupported_acceptance_count"] for row in measured),
        "discovered_rules": sum(len(row["discovered_rules"]) for row in measured),
        "supported_emitted": sum(row["supported_emitted"] for row in measured),
        "codes": dict(Counter(
            item["code"] for row in measured for item in row["identifiability"])),
        "quality": _quality(measured),
        "by_world_split": {},
        "ablation_cycle_seed_400": ablation,
        "reservoir": roundtrip(seed=400, steps=3, n_per_block=4),
    }
    for row in measured:
        key = f"{row['world']}:{row['split']}"
        bucket = summary["by_world_split"].setdefault(key, {
            "n": 0, "proposed": 0, "executed": 0, "improvement": 0, "once": 0,
        })
        bucket["n"] += 1
        bucket["proposed"] += row["metrics"]["proposed_query_count"]
        bucket["executed"] += row["metrics"]["executed_query_count"]
        bucket["improvement"] += row["metrics"]["identifiability_improvement"]
        bucket["once"] += row["metrics"]["identifiability_improvement_once"]
    baseline = next(
        row for row in rows
        if row["world"] == "cycle" and row["split"] == "random" and row["seed"] == 400)
    summary["baseline_cycle_seed_400"] = {
        "proposed": baseline["metrics"]["proposed_query_count"],
        "executed": baseline["metrics"]["executed_query_count"],
        "improvement": baseline["metrics"]["identifiability_improvement"],
        "once": baseline["metrics"]["identifiability_improvement_once"],
        "accuracy": baseline["metrics"]["prediction_accuracy"],
        "coverage": baseline["metrics"]["prediction_coverage"],
        "codes": [item["code"] for item in baseline["identifiability"]],
        "pairs": [
            {
                "a": pair["hypothesis_id_a"],
                "b": pair["hypothesis_id_b"],
                "identifiable": pair["identifiable"],
                "train_a": pair["training_consistency_a"],
                "train_b": pair["training_consistency_b"],
            }
            for pair in baseline["pairs"]
        ],
    }
    path = Path("examples/active_identification_rows.jsonl")
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8")
    summary_path = Path("examples/active_identification_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

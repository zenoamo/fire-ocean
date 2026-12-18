"""Separate the reasons a hypothesis class refuses an answer.

Rules are the ones in ``fire_ocean/limit_diagnosis.py``, fixed
before this run.  Word length stays 3.  The half-coverage count
is printed because the previous experiment defined it; it is not
a label.  Seeds 0-15 repeat that experiment's class decisions.
Seeds 16-31 were not used to write the labels.

The class is always fit on the 0.6/0.2 split.  Partial
observations are train+validation.  Complete observations are the
whole world, which includes edges the split held out: that row
describes a larger observation beside the same class fit.  It
does not refit the class.  Probe objects are not an input to the
label.

Ablations, same class fit:

- baseline: the existing accept bit, named ACCEPTED or REJECTED
- diagnostic, coverage off: no INSUFFICIENT_EVIDENCE label
- diagnostic, coverage on: the full label set
- independent check: coverage-on labels again, plus probe scores
  kept beside the label, and a scramble of probe objects

    python examples/evaluate_limit_diagnosis.py
"""

from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path

import numpy as np

from fire_ocean.generalization import World
from fire_ocean.graph import Triple
from fire_ocean.heldout_families import (make_bitflip_world, make_cycle_world,
                                         make_random_maps,
                                         make_reflection_world,
                                         make_torus_world)
from fire_ocean.limit_diagnosis import (LABELS, diagnose_result)
from fire_ocean.structure_search import search_structure, split_three
from fire_ocean.weakness import TRAIN_FRAC, VAL_FRAC


_SPEC = importlib.util.spec_from_file_location(
    "evaluate_limit_discovery",
    Path(__file__).with_name("evaluate_limit_discovery.py"))
_PREV = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PREV)
make_order4_world = _PREV.make_order4_world
_corrupt = _PREV._corrupt

REGRESSION = tuple(range(16))
REPLICATION = tuple(range(16, 32))
# Class-accept counts from docs/limit-discovery.md, seeds 0-15.
REGRESSION_ACCEPTED = {
    "reflection": 0,
    "random2": 0,
    "order4": 0,
    "cycle": 13,
    "torus": 16,
    "bitflip": 16,
}


def make_conflict_world(seed: int) -> World:
    """One relation states two objects.  Not a schema."""
    rng = np.random.default_rng(seed)
    names = [f"k{int(i)}" for i in rng.permutation(4)]
    triples = [
        Triple(names[0], "f", names[1]),
        Triple(names[0], "f", names[2]),
        Triple(names[1], "g", names[3]),
        Triple(names[3], "g", names[1]),
        Triple(names[2], "g", names[0]),
    ]
    return World("conflict", list(names), ["f", "g"], list(names), [],
                 triples)


def _worlds():
    return (
        ("reflection", make_reflection_world),
        ("random2", lambda seed: make_random_maps(seed, n_relations=2)),
        ("order4", make_order4_world),
        ("cycle", make_cycle_world),
        ("torus", make_torus_world),
        ("bitflip", make_bitflip_world),
        ("conflict", make_conflict_world),
    )


def _half(diagnosis) -> bool:
    return diagnosis.fragment_at((diagnosis.n_entities + 1) // 2)


def _baseline(diagnosis) -> str:
    return "ACCEPTED" if diagnosis.class_accepted else "REJECTED"


def _measure(maker, seeds: tuple[int, ...]) -> list[dict]:
    rows = []
    for seed in seeds:
        world = maker(seed)
        train, val, probe = split_three(
            world.task, seed, TRAIN_FRAC, VAL_FRAC)
        result = search_structure(
            train, val, probe, world.entities, seed=seed)
        observed = {
            "partial": train + val,
            "complete": list(world.task),
            "noise1": _corrupt(list(world.task), world.entities, 1),
            "noise2": _corrupt(list(world.task), world.entities, 2),
        }
        labels = {}
        records = {}
        for scope, triples in observed.items():
            for coverage in (False, True):
                diagnosis = diagnose_result(
                    result, triples, world.entities,
                    known_relations=world.relations,
                    use_coverage=coverage, seed=seed)
                key = (scope, coverage)
                labels[key] = diagnosis.status
                records[key] = diagnosis
        partial = records[("partial", True)]
        rows.append({
            "seed": seed,
            "accepted": bool(result.accepted),
            "baseline": _baseline(partial),
            "labels": labels,
            "partial": partial,
            "gap": float(result.posterior_gap),
            "probe_accuracy": float(result.test_accuracy),
            "probe_conditional": float(result.test_conditional),
            "probe_coverage": float(result.test_coverage),
            "mirror": all(item.gate_mirror_ok for item in records.values()),
        })
    return rows


def _counts(labels: list[str]) -> str:
    found = Counter(labels)
    return " ".join(f"{name}={found.get(name, 0)}" for name in LABELS)


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def _print_block(title: str, rows_by_family: dict[str, list[dict]],
                 scope: str, coverage: bool) -> None:
    print(title)
    for name, rows in rows_by_family.items():
        labels = [row["labels"][(scope, coverage)] for row in rows]
        print(f"  {name:<12} {_counts(labels)}")


def _differ(left: list[str], right: list[str]) -> str:
    n = len(left)
    changed = sum(a != b for a, b in zip(left, right))
    return f"{changed}/{n}"


def main() -> None:
    makers = dict(_worlds())
    measured = {
        name: {
            "regression": _measure(maker, REGRESSION),
            "replication": _measure(maker, REPLICATION),
        }
        for name, maker in makers.items()
    }

    print("regression seeds 0-15, class accept bit against the previous note")
    for name, expected in REGRESSION_ACCEPTED.items():
        got = sum(row["accepted"] for row in measured[name]["regression"])
        mark = "MATCH" if got == expected else "DIFF"
        print(f"  {name:<12} accepted {got}/16  previous {expected}/16  {mark}")
    mirrors = sum(
        1 for block in measured.values() for rows in block.values()
        for row in rows if not row["mirror"])
    print(f"gate mirror failures: {mirrors}")

    for span, key in (("0-15", "regression"), ("16-31", "replication")):
        print()
        print(f"seeds {span}, partial observation, coverage on")
        _print_block("", {name: measured[name][key] for name in makers},
                     "partial", True)
        print(f"seeds {span}, complete observation, coverage on")
        _print_block("", {name: measured[name][key] for name in makers},
                     "complete", True)
        print(f"seeds {span}, partial observation, coverage off")
        _print_block("", {name: measured[name][key] for name in makers},
                     "partial", False)

    print()
    print("half-coverage fragment, recorded, not a label")
    for span, key in (("0-15", "regression"), ("16-31", "replication")):
        for name in ("reflection", "random2", "order4"):
            rows = measured[name][key]
            hits = sum(_half(row["partial"]) for row in rows)
            defined = _mean([row["partial"].min_defined for row in rows])
            print(f"  {span} {name:<12} half={hits}/16  "
                  f"mean_min_defined={defined:.3f}")

    print()
    print("pair separations (labels that differ)")
    print(f"  {'pair':<42} {'span':<6} {'base':>7} {'nocov':>7} {'cov':>7}")
    pairs = (
        ("reflection partial/complete", "reflection", "partial",
         "reflection", "complete"),
        ("reflection/order4 complete", "reflection", "complete",
         "order4", "complete"),
        ("order4/random2 complete", "order4", "complete",
         "random2", "complete"),
        ("conflict/random2 partial", "conflict", "partial",
         "random2", "partial"),
        ("reflection complete/noise1", "reflection", "complete",
         "reflection", "noise1"),
    )
    for title, left_name, left_scope, right_name, right_scope in pairs:
        for span, key in (("0-15", "regression"), ("16-31", "replication")):
            left_rows = measured[left_name][key]
            right_rows = measured[right_name][key]
            base = _differ(
                [row["baseline"] for row in left_rows],
                [row["baseline"] for row in right_rows])
            bare = _differ(
                [row["labels"][(left_scope, False)] for row in left_rows],
                [row["labels"][(right_scope, False)] for row in right_rows])
            full = _differ(
                [row["labels"][(left_scope, True)] for row in left_rows],
                [row["labels"][(right_scope, True)] for row in right_rows])
            print(f"  {title:<42} {span:<6} {base:>7} {bare:>7} {full:>7}")

    print()
    print("noise on the complete reflection map, coverage on")
    for span, key in (("0-15", "regression"), ("16-31", "replication")):
        rows = measured["reflection"][key]
        for scope in ("complete", "noise1", "noise2"):
            labels = [row["labels"][(scope, True)] for row in rows]
            print(f"  {span} {scope:<10} {_counts(labels)}")

    print()
    print("leading gate failure when the class rejects, seeds 16-31, complete")
    for name in ("reflection", "random2", "order4", "conflict"):
        reasons = Counter()
        for row in measured[name]["replication"]:
            if row["accepted"]:
                continue
            reason = "+".join(row["partial"].leading_failure) or "(none)"
            reasons[reason] += 1
        text = " ".join(f"{reason}={count}" for reason, count in reasons.most_common())
        print(f"  {name:<12} {text}")

    print()
    print("SUPPORTED calibration, seeds 16-31, partial, coverage on")
    print("gap is the class-internal posterior gap; conditional is "
          "probe accuracy among answered queries")
    supported = []
    unidentified = 0
    accepted = 0
    for name in makers:
        for row in measured[name]["replication"]:
            if row["accepted"]:
                accepted += 1
            if row["labels"][("partial", True)] == "UNIDENTIFIED":
                unidentified += 1
            if row["labels"][("partial", True)] == "SUPPORTED":
                supported.append(row)
    gaps = [round(row["gap"], 3) for row in supported]
    print(f"  accepted={accepted} unidentified={unidentified} "
          f"supported={len(supported)}")
    if supported:
        print(f"  mean_gap={_mean([row['gap'] for row in supported]):.3f} "
              f"distinct_gap={len(set(gaps))} "
              f"mean_conditional={_mean([row['probe_conditional'] for row in supported]):.3f} "
              f"mean_probe_coverage={_mean([row['probe_coverage'] for row in supported]):.3f} "
              f"mean_probe_accuracy={_mean([row['probe_accuracy'] for row in supported]):.3f}")
    else:
        print("  no SUPPORTED row; the gap was not compared to probe accuracy")

    print()
    print("probe-object scramble, seeds 16-19, status must match")
    mismatches = 0
    checks = 0
    for name in ("reflection", "bitflip", "order4"):
        maker = makers[name]
        for seed in range(16, 20):
            world = maker(seed)
            train, val, probe = split_three(
                world.task, seed, TRAIN_FRAC, VAL_FRAC)
            clean = search_structure(
                train, val, probe, world.entities, seed=seed)
            scrambled = [Triple(item.subject, item.relation, "zzz")
                         for item in probe]
            dirty = search_structure(
                train, val, scrambled, world.entities, seed=seed)
            left = diagnose_result(
                clean, train + val, world.entities,
                known_relations=world.relations)
            right = diagnose_result(
                dirty, train + val, world.entities,
                known_relations=world.relations)
            checks += 1
            same = (left.status == right.status
                    and left.exact_laws == right.exact_laws
                    and left.fragment_laws == right.fragment_laws
                    and left.passing == right.passing
                    and left.min_defined == right.min_defined)
            mismatches += 0 if same else 1
    print(f"  mismatches {mismatches}/{checks}")


if __name__ == "__main__":
    main()

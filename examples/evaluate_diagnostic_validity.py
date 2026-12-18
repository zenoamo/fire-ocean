"""Validity of the fit label and the expressibility axis.

Rules are fixed in ``fire_ocean/limit_diagnosis.py``.  This script
does not change them.  Seeds 0-15 and 16-31 repeat worlds already
measured: one class fit on the 0.6/0.2 split of the full world,
then the partial and complete observations are labeled beside
that same fit.  One and two retargeted edges use that same fit.

Seeds 100-103 were not used to write the rules.  Each condition
is fit on the observation under judgment, so a prefix, a suffix,
or a corrupted map is not scored by a fit that saw the other
edges.  The condition list is fixed in ``GENERALIZATION_NAMES``.

A retired description is printed and is not a label: the fit
rejected, the observation is total, and a length-3 identity
holds on every entity.  Cycle rows are the counterexample that
this description is not class inexpressibility.

    python examples/evaluate_diagnostic_validity.py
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
from fire_ocean.limit_diagnosis import (EXPRESSIBILITY, LABELS,
                                        diagnose_result)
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
GENERALIZATION = tuple(range(100, 104))

# Accept counts in docs/limit-discovery.md, seeds 0-15.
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


def _ordered(triples: list[Triple]) -> list[Triple]:
    return sorted(triples, key=lambda item: (
        item.relation, item.subject, item.obj))


def _keep(triples: list[Triple], rate: float, position: str) -> list[Triple]:
    ordered = _ordered(triples)
    count = max(1, int(len(ordered) * rate))
    if position == "prefix":
        return ordered[:count]
    if position == "suffix":
        return ordered[-count:]
    raise ValueError(position)


def _pack(diagnosis, result) -> dict:
    return {
        "status": diagnosis.status,
        "express": diagnosis.expressibility,
        "basis": diagnosis.expressibility_basis,
        "score": diagnosis.max_class_consistency,
        "fit_rejected": diagnosis.fit_rejected,
        "accepted": bool(result.accepted),
        "legacy": (diagnosis.fit_rejected and diagnosis.coverage_total
                   and bool(diagnosis.exact_laws)),
        "exact": bool(diagnosis.exact_laws),
        "discovered": len(diagnosis.discovered_rules),
        "total": diagnosis.coverage_total,
        "gap": float(result.posterior_gap),
        "confidence": diagnosis.confidence_assigned,
        "leading": diagnosis.leading_failure,
        "mirror": diagnosis.gate_mirror_ok,
        "probe_acc": float(result.test_accuracy),
        "probe_cond": float(result.test_conditional),
        "probe_cov": float(result.test_coverage),
        "min_defined": diagnosis.min_defined,
        "family": diagnosis.class_family,
    }


def _label(result, observed, world, seed: int) -> dict:
    diagnosis = diagnose_result(
        result, observed, world.entities, seed=seed,
        known_relations=world.relations)
    return _pack(diagnosis, result)


def _measure(maker, seeds: tuple[int, ...], *, noise: bool) -> list[dict]:
    """One fit per seed.  Later observations do not refit it.

    Noise rows retarget edges of the complete map and are judged
    beside that same fit.  They are computed only for the
    families the regression section prints.
    """
    rows = []
    for seed in seeds:
        world = maker(seed)
        train, val, probe = split_three(
            world.task, seed, TRAIN_FRAC, VAL_FRAC)
        result = search_structure(
            train, val, probe, world.entities, seed=seed)
        scopes = {
            "partial": train + val,
            "complete": list(world.task),
        }
        if noise:
            scopes["noise1"] = _corrupt(
                list(world.task), world.entities, 1)
            scopes["noise2"] = _corrupt(
                list(world.task), world.entities, 2)
        rows.append({
            "seed": seed,
            "accepted": bool(result.accepted),
            "scopes": {
                name: _label(result, triples, world, seed)
                for name, triples in scopes.items()
            },
        })
    return rows


def _counts(rows: list[dict], field: str, vocabulary: tuple[str, ...]) -> str:
    found = Counter(row[field] for row in rows)
    return " ".join(f"{name}={found.get(name, 0)}" for name in vocabulary)


def _print_axes(title: str, rows: list[dict]) -> None:
    print(f"  {title}")
    print(f"    fit {_counts(rows, 'status', LABELS)}")
    print(f"    express {_counts(rows, 'express', EXPRESSIBILITY)}")
    legacy = sum(1 for row in rows if row["legacy"])
    leaked = sum(1 for row in rows
                 if row["legacy"] and row["express"] == "CLASS_INEXPRESSIBLE")
    scores = [row["score"] for row in rows if row["score"] is not None]
    score = (f"{sum(scores) / len(scores):.3f}" if scores else "none")
    print(f"    retired_word_and_reject={legacy} "
          f"of_which_class_inexpressible={leaked} "
          f"mean_best_consistency={score}")


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def _generalization_case(name: str, seed: int) -> tuple[World, list[Triple]]:
    """Listed before the run.  Do not extend this tuple after results."""
    if name == "cycle_n8":
        world = make_cycle_world(seed, n=8)
        return world, list(world.task)
    if name == "cycle_n6":
        world = make_cycle_world(seed, n=6)
        return world, list(world.task)
    if name == "cycle_n10":
        world = make_cycle_world(seed, n=10)
        return world, list(world.task)
    if name == "reflection_n6":
        world = make_reflection_world(seed, n=6)
        return world, list(world.task)
    if name == "reflection_n10":
        world = make_reflection_world(seed, n=10)
        return world, list(world.task)
    if name == "reflection_rate30_prefix":
        world = make_reflection_world(seed)
        return world, _keep(list(world.task), 0.3, "prefix")
    if name == "reflection_rate50_prefix":
        world = make_reflection_world(seed)
        return world, _keep(list(world.task), 0.5, "prefix")
    if name == "reflection_rate50_suffix":
        world = make_reflection_world(seed)
        return world, _keep(list(world.task), 0.5, "suffix")
    if name == "reflection_rate90_prefix":
        world = make_reflection_world(seed)
        return world, _keep(list(world.task), 0.9, "prefix")
    if name == "random_n6_rel3":
        world = make_random_maps(seed, n=6, n_relations=3)
        return world, list(world.task)
    if name == "random_n8_rel4":
        world = make_random_maps(seed, n=8, n_relations=4)
        return world, list(world.task)
    if name == "bitflip_n4":
        world = make_bitflip_world(seed, dim=2)
        return world, list(world.task)
    if name == "order4":
        world = make_order4_world(seed)
        return world, list(world.task)
    if name == "cycle_noise":
        world = make_cycle_world(seed)
        edges = max(1, round(0.125 * len(world.task)))
        return world, _corrupt(list(world.task), world.entities, edges)
    if name == "reflection_noise":
        world = make_reflection_world(seed)
        edges = max(1, round(0.125 * len(world.task)))
        return world, _corrupt(list(world.task), world.entities, edges)
    raise KeyError(name)


GENERALIZATION_NAMES = (
    "cycle_n8", "cycle_n6", "cycle_n10",
    "reflection_n6", "reflection_n10",
    "reflection_rate30_prefix", "reflection_rate50_prefix",
    "reflection_rate50_suffix", "reflection_rate90_prefix",
    "random_n6_rel3", "random_n8_rel4",
    # 16 entities and 4 bit relations did not return a fit within
    # 90 seconds on seed 100, before any label was read.  That
    # cell is not in this list.  Entity count still varies on
    # the cycle, the reflection, and the 4-entity bitflip.
    "bitflip_n4", "order4",
    "cycle_noise", "reflection_noise",
)


def _fit_observation(world: World, observed: list[Triple], seed: int) -> dict:
    """Fit only the observation this condition is judging."""
    train, val, probe = split_three(
        observed, seed, TRAIN_FRAC, VAL_FRAC)
    result = search_structure(
        train, val, probe, world.entities, seed=seed)
    return _label(result, observed, world, seed)


def main() -> None:
    makers = dict(_worlds())
    noise_families = {"reflection", "cycle", "order4", "random2"}
    measured = {}
    for name, maker in makers.items():
        measured[name] = {}
        for span, seeds in (("0-15", REGRESSION), ("16-31", REPLICATION)):
            print(f"measuring {name} seeds {span}", flush=True)
            measured[name][span] = _measure(
                maker, seeds, noise=name in noise_families)

    print("regression seeds 0-15, class accept bit against the previous note")
    for name, expected in REGRESSION_ACCEPTED.items():
        got = sum(row["accepted"] for row in measured[name]["0-15"])
        mark = "MATCH" if got == expected else "DIFF"
        print(f"  {name:<12} accepted {got}/16  previous {expected}/16  {mark}")
    mirrors = sum(
        1 for block in measured.values() for rows in block.values()
        for row in rows
        for scope in row["scopes"].values()
        if not scope["mirror"])
    discovered = sum(
        scope["discovered"]
        for block in measured.values() for rows in block.values()
        for row in rows for scope in row["scopes"].values())
    print(f"gate mirror failures: {mirrors}")
    print(f"discovered_rules entries: {discovered}")

    for span in ("0-15", "16-31"):
        for scope in ("partial", "complete"):
            print()
            print(f"seeds {span} {scope}, same fit, two axes")
            for name in makers:
                rows = [row["scopes"][scope] for row in measured[name][span]]
                _print_axes(name, rows)

    print()
    print("edge retarget on the complete map, same fit as the clean world")
    for span in ("0-15", "16-31"):
        for name in ("reflection", "cycle", "order4", "random2"):
            print(f"seeds {span} {name}")
            for scope in ("complete", "noise1", "noise2"):
                rows = [row["scopes"][scope] for row in measured[name][span]]
                _print_axes(scope, rows)

    print()
    print("cycle complete, retired word-and-reject versus expressibility")
    for span in ("0-15", "16-31"):
        rows = [row["scopes"]["complete"] for row in measured["cycle"][span]]
        retired = [row for row in rows if row["legacy"]]
        print(f"  seeds {span} complete={len(rows)} "
              f"retired={len(retired)} "
              f"express {_counts(retired, 'express', EXPRESSIBILITY) if retired else 'none'}")
        families = Counter(
            row["basis"].split()[0] for row in rows if row["basis"])
        print(f"    best_family {dict(families)}")

    print()
    print("conflict, contradiction against the observed range")
    for span in ("0-15", "16-31"):
        partial = [row["scopes"]["partial"] for row in measured["conflict"][span]]
        complete = [row["scopes"]["complete"] for row in measured["conflict"][span]]
        only_complete = sum(
            left["status"] != "CONTRADICTED" and right["status"] == "CONTRADICTED"
            for left, right in zip(partial, complete))
        print(f"  seeds {span} contradicted_only_when_complete={only_complete}/16")

    print()
    print("SUPPORTED on partial observations, gap versus probe")
    for span in ("0-15", "16-31"):
        supported = []
        for name in makers:
            for row in measured[name][span]:
                item = row["scopes"]["partial"]
                if item["status"] == "SUPPORTED":
                    supported.append(item)
        print(f"  seeds {span} n={len(supported)}")
        if not supported:
            continue
        gaps = [round(row["gap"], 3) for row in supported]
        refused = sum(1 for row in supported if not row["confidence"])
        print(f"    mean_gap={_mean([row['gap'] for row in supported]):.3f} "
              f"distinct_gap={len(set(gaps))} "
              f"confidence_refused={refused} "
              f"mean_conditional={_mean([row['probe_cond'] for row in supported]):.3f} "
              f"mean_probe_coverage={_mean([row['probe_cov'] for row in supported]):.3f} "
              f"mean_probe_accuracy={_mean([row['probe_acc'] for row in supported]):.3f}")

    print()
    print("leading gate failure when the class rejects, partial record")
    for span in ("0-15", "16-31"):
        for name in ("reflection", "random2", "order4", "cycle"):
            reasons = Counter()
            for row in measured[name][span]:
                if row["accepted"]:
                    continue
                item = row["scopes"]["partial"]
                reason = "+".join(item["leading"]) or "(none)"
                reasons[reason] += 1
            text = " ".join(
                f"{reason}={count}" for reason, count in reasons.most_common())
            print(f"  {span} {name:<12} {text}")

    print()
    print("seeds 100-103, fit on the observation under judgment")
    generalized_discovered = 0
    for name in GENERALIZATION_NAMES:
        rows = []
        for seed in GENERALIZATION:
            world, observed = _generalization_case(name, seed)
            row = _fit_observation(world, observed, seed)
            generalized_discovered += row["discovered"]
            rows.append(row)
        _print_axes(name, rows)
        partial_inexpressible = sum(
            1 for row in rows
            if not row["total"] and row["express"] == "CLASS_INEXPRESSIBLE")
        if partial_inexpressible:
            print(f"    NON_TOTAL_CLASS_INEXPRESSIBLE={partial_inexpressible}")
    print(f"discovered_rules entries: {generalized_discovered}")


if __name__ == "__main__":
    main()

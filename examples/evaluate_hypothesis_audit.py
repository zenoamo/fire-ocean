"""Compare the audit with the existing training selector.

Seeds 300–303 are new.  The training bar, the acceptance gate,
and ``discovered_rules`` are not changed.  Held-out objects are
not an input to fitting.  A row that cannot be split is
``unmeasured`` and is not a success or a failure.
"""

from __future__ import annotations

import json
from pathlib import Path

from fire_ocean.graph import Triple
from fire_ocean.heldout_families import (
    make_bitflip_world,
    make_cycle_world,
    make_random_maps,
    make_reflection_world,
    make_torus_world,
)
from fire_ocean.hypothesis_audit import ablation_on_split, audit_hypotheses
from fire_ocean.memory_reversibility import roundtrip
from fire_ocean.representation_holdout import (
    holdout_by_subject,
    involution_half,
    measure_holdout,
    name_half,
    random_split,
)


SEEDS = (300, 301, 302, 303)


def _worlds(seed: int):
    return [
        make_reflection_world(seed, n=6),
        make_random_maps(seed, n=6, n_relations=2),
        make_cycle_world(seed, n=6),
        make_bitflip_world(seed, dim=2),
        make_torus_world(seed, width=2, height=2),
    ]


def _splits(world, seed: int):
    rows = []
    train, held = random_split(world.task, seed, 0.5)
    rows.append(("random", train, held, None))
    train, held = random_split(world.task, seed, 0.3)
    rows.append(("partial", train, held, None))
    subjects = name_half(world.entities)
    train, held = holdout_by_subject(world.task, subjects)
    rows.append(("entity", train, held, None))
    relation = sorted(world.relations)[0]
    train = [item for item in world.task if item.relation != relation]
    held = [item for item in world.task if item.relation == relation]
    rows.append(("relation", train, held, None))
    region = _region(world)
    if region is None:
        rows.append(("region", [], [], "no structural region for this family"))
    else:
        train, held = holdout_by_subject(world.task, region)
        rows.append(("region", train, held, None))
    return rows


def _region(world):
    if world.family == "bitflip":
        return involution_half(world.task, world.entities)
    if world.family == "random":
        return None
    relation = {"cycle": "step1", "reflection": "rot", "torus": "east"}.get(
        world.family)
    if relation is None:
        return None
    from fire_ocean.representation_holdout import follow_arc
    arc = follow_arc(world.task, relation, len(world.entities))
    if arc is None:
        return None
    return set(arc[len(arc) // 2:])


def _noise(world, seed: int):
    triples = list(world.task)
    if not triples:
        return triples
    index = seed % len(triples)
    triple = triples[index]
    replacement = world.entities[0]
    if replacement == triple.obj and len(world.entities) > 1:
        replacement = world.entities[1]
    triples[index] = type(triple)(triple.subject, triple.relation, replacement)
    return triples


def main() -> None:
    out_dir = Path("examples")
    rows = []
    for seed in SEEDS:
        for world in _worlds(seed):
            for kind, train, held, reason in _splits(world, seed):
                if reason is not None:
                    rows.append({
                        "seed": seed,
                        "world": world.family,
                        "split": kind,
                        "status": "unmeasured",
                        "reason": reason,
                    })
                    continue
                result = audit_hypotheses(
                    train, held, world.entities, seed=seed)
                payload = result.as_dict()
                legacy = measure_holdout(
                    train, held, world.entities, seed=seed)
                selected = legacy.selected
                payload.update({
                    "seed": seed,
                    "world": world.family,
                    "split": kind,
                    "noise": False,
                    "conflict": False,
                    "legacy_status": legacy.status,
                    "legacy_family": None if selected is None else selected.family,
                    "legacy_detail": None if selected is None else selected.detail,
                    "legacy_train_consistency": None if selected is None else selected.train_consistency,
                    "legacy_heldout_consistency": None if selected is None else selected.heldout_consistency,
                    "legacy_discovered_rules": list(legacy.discovered_rules),
                })
                rows.append(payload)
            noisy = _noise(world, seed)
            train, held = random_split(noisy, seed, 0.5)
            result = audit_hypotheses(train, held, world.entities, seed=seed)
            payload = result.as_dict()
            payload.update({
                "seed": seed,
                "world": world.family,
                "split": "random",
                "noise": True,
                "conflict": False,
            })
            rows.append(payload)
            first = world.task[0]
            train = list(world.task[:-1])
            train.append(Triple(first.subject, first.relation, "not-" + first.obj))
            held = [world.task[-1]]
            result = audit_hypotheses(train, held, world.entities, seed=seed)
            payload = result.as_dict()
            payload.update({
                "seed": seed,
                "world": world.family,
                "split": "random",
                "noise": False,
                "conflict": True,
            })
            rows.append(payload)
    cycle = make_cycle_world(300, n=6)
    train, held = random_split(cycle.task, 300, 0.5)
    ablation = ablation_on_split(train, held, cycle.entities, seed=300)
    reservoir = roundtrip(seed=300, steps=3, n_per_block=4)
    path = out_dir / "hypothesis_audit_rows.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary = {
        "rows": len(rows),
        "ablation": ablation,
        "reservoir": reservoir,
        "path": str(path),
    }
    summary_path = out_dir / "hypothesis_audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

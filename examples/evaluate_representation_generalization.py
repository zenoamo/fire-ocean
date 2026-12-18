"""Does a training-fit hypothesis predict triples it did not see?

Rules below were written before the run.  They are not retuned
after the printout.  The acceptance gate, the word length, the
0.999 bar, the diagnostic labels, and ``discovered_rules`` are
untouched.  A timeout is ``unmeasured``, and unmeasured rows
are left out of every rate.

Seeds 200-203 were not used in the earlier notes.  The split
RNG is ``numpy`` Generator(seed), a different stream from the
world constructor.  Held-out triples are not passed to
``score_hypotheses``.

Splits, for a complete map:

- random: half the triples, fraction 0.5
- random_p30: fraction 0.3, base worlds except the torus
- entity: outgoing triples of the second half of sorted names
- region: a structural block defined below, or unmeasured
  when no structural block is defined
- relation: each relation held out in turn, named in the row
- random_noise1 / random_noise2: one or two retargeted edges,
  then the 0.5 random split, on the n=8 worlds except the torus

The region rule, fixed here, does not read a hypothesis score:

- reflection: the second half of the ``rot`` cycle begun at
  the earliest name
- cycle: the same walk on ``step1``
- torus: the second half of the ``east`` cycles, cycles
  ordered by their earliest name
- order-4: the ``p`` cycle that contains the earliest name
- bitflip: one side of the involution coordinates from
  ``involution_half``
- random maps: no structural region; the row is unmeasured
  and is not replaced by the name split

    python examples/evaluate_representation_generalization.py
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import traceback

from fire_ocean.heldout_families import (make_bitflip_world, make_cycle_world,
                                         make_random_maps,
                                         make_reflection_world,
                                         make_torus_world)
from fire_ocean.representation_holdout import (
    MEASURED, UNMEASURED, cycle_components, follow_arc, holdout_by_subject,
    involution_half, measure_holdout, name_half, random_split,
    reference_selection)
from fire_ocean.limit_diagnosis import TRAIN_CONSISTENCY


_SPEC = importlib.util.spec_from_file_location(
    "evaluate_limit_discovery",
    Path(__file__).with_name("evaluate_limit_discovery.py"))
_PREV = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PREV)
make_order4_world = _PREV.make_order4_world
_corrupt = _PREV._corrupt

SEEDS = (200, 201, 202, 203)
TRAIN_FRACTION = 0.5
LOW_FRACTION = 0.3
TIMEOUT_S = 45.0
ROWS_PATH = Path(__file__).with_name(
    "representation_generalization_rows.jsonl")

# Noise and the 0.3 cut are not run on the torus.  That exclusion
# is part of the grid, not a response to a timeout.
_NOISE_AND_RATE = {"reflection", "random2", "order4", "cycle", "bitflip"}


def _worlds():
    return (
        ("reflection", "reflection", lambda seed: make_reflection_world(seed)),
        ("random2", "random",
         lambda seed: make_random_maps(seed, n_relations=2)),
        ("order4", "order4", make_order4_world),
        ("cycle", "cycle", lambda seed: make_cycle_world(seed)),
        ("torus", "torus", lambda seed: make_torus_world(seed)),
        ("bitflip", "bitflip", lambda seed: make_bitflip_world(seed)),
        ("reflection_n6", "reflection",
         lambda seed: make_reflection_world(seed, n=6)),
        ("reflection_n10", "reflection",
         lambda seed: make_reflection_world(seed, n=10)),
        ("cycle_n6", "cycle", lambda seed: make_cycle_world(seed, n=6)),
        ("cycle_n10", "cycle", lambda seed: make_cycle_world(seed, n=10)),
        ("random_n6_rel2", "random",
         lambda seed: make_random_maps(seed, n=6, n_relations=2)),
        ("random_n8_rel4", "random",
         lambda seed: make_random_maps(seed, n=8, n_relations=4)),
        ("bitflip_n4", "bitflip",
         lambda seed: make_bitflip_world(seed, dim=2)),
    )


def structural_region(kind: str, task, entities) -> set[str] | None:
    half = len(entities) // 2
    if kind == "reflection":
        arc = follow_arc(task, "rot", len(entities))
    elif kind == "cycle":
        arc = follow_arc(task, "step1", len(entities))
    elif kind == "torus":
        rows = cycle_components(task, "east")
        if not rows:
            return None
        return {entity for row in rows[len(rows) // 2:] for entity in row}
    elif kind == "order4":
        cycles = cycle_components(task, "p")
        if not cycles:
            return None
        return set(cycles[0])
    elif kind == "bitflip":
        return involution_half(task, entities)
    elif kind == "random":
        return None
    else:
        raise KeyError(kind)
    if arc is None or len(arc) != len(entities):
        return None
    return set(arc[half:])


def _row_dict(label: str, seed: int, split: str, held_relation: str,
              n_entities: int, row) -> dict:
    def cand(item):
        if item is None:
            return None
        return {
            "family": item.family,
            "detail": item.detail,
            "n_factors": item.n_factors,
            "train_consistency": item.train_consistency,
            "train_predictive": item.train_predictive,
            "train_abstain": item.train_abstain,
            "heldout_consistency": item.heldout_consistency,
            "heldout_conditional": item.heldout_conditional,
            "heldout_abstain": item.heldout_abstain,
        }

    selected = cand(row.selected)
    merge = cand(row.merge)
    stages = None
    if merge is not None:
        stages = n_entities - merge["n_factors"]
    return {
        "world": label,
        "seed": seed,
        "split": split,
        "held_relation": held_relation,
        "n_entities": n_entities,
        "status": row.status,
        "reason": row.reason,
        "selected": selected,
        "merge": merge,
        "merge_stages": stages,
        "simpler": cand(row.simpler),
        "reference_family": row.reference_family,
        "reference_detail": row.reference_detail,
        "hypothesis_changed": row.hypothesis_changed,
        "runtime_s": row.runtime_s,
        "tracemalloc_peak": row.tracemalloc_peak,
        "rss_bytes": row.rss_bytes,
        "discovered_rules": list(row.discovered_rules),
        "reproduced": row.reproduced,
        "generalized": row.generalized,
        "gap": row.gap,
        "alternatives": [cand(item) for item in row.alternatives],
    }


def _unmeasured(label, seed, split, held_relation, n_entities, reason):
    return {
        "world": label, "seed": seed, "split": split,
        "held_relation": held_relation, "n_entities": n_entities,
        "status": UNMEASURED, "reason": reason,
        "selected": None, "merge": None, "merge_stages": None,
        "simpler": None, "reference_family": None,
        "reference_detail": None, "hypothesis_changed": None,
        "runtime_s": None, "tracemalloc_peak": None, "rss_bytes": None,
        "discovered_rules": [], "reproduced": None,
        "generalized": None, "gap": None, "alternatives": [],
    }


def _measure(label, seed, split, held_relation, task, entities,
             train, held, reference):
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(
        measure_holdout, train, held, entities, seed=seed,
        reference=reference)
    try:
        row = future.result(timeout=TIMEOUT_S)
    except TimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        return _unmeasured(
            label, seed, split, held_relation, len(entities),
            f"timeout {TIMEOUT_S:.0f}s")
    except Exception as exc:  # a fit bug is not a class result
        pool.shutdown(wait=False, cancel_futures=True)
        traceback.print_exc()
        return _unmeasured(
            label, seed, split, held_relation, len(entities),
            f"error {type(exc).__name__}: {exc}")
    else:
        pool.shutdown(wait=True)
    return _row_dict(label, seed, split, held_relation, len(entities), row)


def _plans(label: str, kind: str, seed: int, world):
    """Yield (split, held_relation, task, train, held) or a reason."""
    task = list(world.task)
    entities = list(world.entities)
    yield ("random", "", task, *random_split(task, seed, TRAIN_FRACTION))
    yield ("entity", "", task, *holdout_by_subject(task, name_half(entities)))
    region = structural_region(kind, task, entities)
    if region is None:
        yield ("region", "", task, None, None, "no structural region")
    else:
        yield ("region", "", task, *holdout_by_subject(task, region))
    for relation in world.relations:
        train = [item for item in task if item.relation != relation]
        held = [item for item in task if item.relation == relation]
        yield ("relation", relation, task, train, held)
    if label not in _NOISE_AND_RATE:
        return
    yield ("random_p30", "", task, *random_split(task, seed, LOW_FRACTION))
    for edges, name in ((1, "random_noise1"), (2, "random_noise2")):
        corrupted = _corrupt(task, entities, edges)
        yield (name, "", corrupted,
               *random_split(corrupted, seed, TRAIN_FRACTION))


def _fmt(value) -> str:
    if value is None:
        return "na"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _print_row(row: dict) -> None:
    selected = row["selected"] or {}
    merge = row["merge"] or {}
    simpler = row["simpler"] or {}
    print(
        f"  {row['world']} seed={row['seed']} split={row['split']}"
        f"{('/' + row['held_relation']) if row['held_relation'] else ''}"
        f" {row['status']}"
        f" sel={selected.get('family', '-')}:{selected.get('detail', '-')}"
        f" train={_fmt(selected.get('train_consistency'))}"
        f" pred={_fmt(selected.get('train_predictive'))}"
        f" held={_fmt(selected.get('heldout_consistency'))}"
        f" cond={_fmt(selected.get('heldout_conditional'))}"
        f" abstain={_fmt(selected.get('heldout_abstain'))}"
        f" gap={_fmt(row['gap'])}"
        f" merge_k={_fmt(merge.get('n_factors'))}"
        f" stages={_fmt(row['merge_stages'])}"
        f" merge_train={_fmt(merge.get('train_consistency'))}"
        f" merge_pred={_fmt(merge.get('train_predictive'))}"
        f" merge_held={_fmt(merge.get('heldout_consistency'))}"
        f" merge_abstain={_fmt(merge.get('heldout_abstain'))}"
        f" simpler={simpler.get('family', '-')}:{simpler.get('detail', '-')}"
        f" simpler_held={_fmt(simpler.get('heldout_consistency'))}"
        f" changed={row['hypothesis_changed']}"
        f" A={row['reproduced']} B={row['generalized']}"
        f" t={_fmt(row['runtime_s'])}s"
        f" peak={row['tracemalloc_peak']} rss={row['rss_bytes']}"
        f" reason={row['reason']}",
        flush=True)


def _rate(rows: list[dict], field: str) -> str:
    measured = [row for row in rows if row["status"] == MEASURED
                and row[field] is not None]
    if not measured:
        return "0/0 measured"
    hits = sum(1 for row in measured if row[field])
    return f"{hits}/{len(measured)} measured"


def main() -> None:
    rows: list[dict] = []
    references: dict[tuple, tuple[str, str] | None] = {}
    for label, kind, maker in _worlds():
        for seed in SEEDS:
            world = maker(seed)
            print(f"measuring {label} seed {seed}", flush=True)
            for split, held_relation, task, train, held, *extra in _plans(
                    label, kind, seed, world):
                if train is None:
                    reason = extra[0] if extra else "unmeasured"
                    row = _unmeasured(
                        label, seed, split, held_relation,
                        len(world.entities), reason)
                    rows.append(row)
                    _print_row(row)
                    continue
                key = (label, seed, tuple(
                    (item.subject, item.relation, item.obj) for item in task))
                if key not in references:
                    references[key] = reference_selection(
                        list(task), list(world.entities), seed=seed)
                row = _measure(
                    label, seed, split, held_relation, task,
                    list(world.entities), train, held, references[key])
                rows.append(row)
                _print_row(row)
    ROWS_PATH.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8")

    measured = [row for row in rows if row["status"] == MEASURED]
    unmeasured = [row for row in rows if row["status"] != MEASURED]
    print()
    print(f"planned={len(rows)} measured={len(measured)} "
          f"unmeasured={len(unmeasured)}")
    print(f"coverage={len(measured)}/{len(rows)}")
    print(f"A {_rate(rows, 'reproduced')}")
    print(f"B {_rate(rows, 'generalized')}")
    both = [row for row in measured
            if row["reproduced"] and row["generalized"]]
    reproduce_only = [row for row in measured
                      if row["reproduced"] and row["generalized"] is False]
    print(f"A_and_B={len(both)}/{len(measured)}")
    print(f"A_and_not_B={len(reproduce_only)}/{len(measured)}")
    print(f"discovered_rules="
          f"{sum(len(row['discovered_rules']) for row in rows)}")
    reasons = Counter(row["reason"] for row in unmeasured)
    print(f"unmeasured_reasons={dict(reasons)}")
    runtimes = [row["runtime_s"] for row in measured if row["runtime_s"]]
    peaks = [row["tracemalloc_peak"] for row in measured
             if row["tracemalloc_peak"]]
    rss = [row["rss_bytes"] for row in measured if row["rss_bytes"]]
    if runtimes:
        print(f"runtime_s min={min(runtimes):.3f} "
              f"median={sorted(runtimes)[len(runtimes) // 2]:.3f} "
              f"max={max(runtimes):.3f}")
    if peaks:
        print(f"tracemalloc_peak_bytes max={max(peaks)}")
    if rss:
        print(f"rss_bytes max={max(rss)}")
    print(f"bar={TRAIN_CONSISTENCY}")
    print()
    print("A and not B")
    for row in reproduce_only:
        selected = row["selected"]
        print(f"  {row['world']} seed={row['seed']} split={row['split']}"
              f"/{row['held_relation']} {selected['family']} "
              f"{selected['detail']} train={selected['train_consistency']:.3f} "
              f"held={selected['heldout_consistency']:.3f} "
              f"abstain={selected['heldout_abstain']:.3f}")
    print()
    print("A and B")
    for row in both:
        selected = row["selected"]
        print(f"  {row['world']} seed={row['seed']} split={row['split']}"
              f"/{row['held_relation']} {selected['family']} "
              f"{selected['detail']} train={selected['train_consistency']:.3f} "
              f"held={selected['heldout_consistency']:.3f} "
              f"cond={selected['heldout_conditional']}")


if __name__ == "__main__":
    main()

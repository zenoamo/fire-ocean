"""Can rejection tell leftover structure from no structure?

The declared class rejects both the reflection world and random
maps: every probe answer is abstention.  This script does not add
a schema and does not score probe accuracy of the residual scan.
The scan never receives probe triples.

Endpoints fixed before the run, seeds 0-15, split 0.6/0.2 as in
``weakness``, word length at most 3, definitional cancellation
excluded:

- Primary: a reduced word is defined on every entity and fixes
  every entity.  Counted on train+validation only.
- Secondary: the word fails nowhere and is defined on at least
  half the entities, rounded up.  Same observed triples.

The complete map is an upper bound, labeled as such.  It uses
edges the split would have held out, so it is not the endpoint.
Noise, length, and the definitional flag are ablations.  The
order-4 world is a stimulus with no intended short law; whether
the class rejects it is measured, not assumed.

    python examples/evaluate_limit_discovery.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fire_ocean.generalization import World
from fire_ocean.graph import Triple
from fire_ocean.heldout_families import (make_bitflip_world, make_cycle_world,
                                         make_random_maps,
                                         make_reflection_world,
                                         make_torus_world)
from fire_ocean.limit_report import residual_scan
from fire_ocean.structure_search import search_structure, split_three
from fire_ocean.weakness import TRAIN_FRAC, VAL_FRAC


SEEDS = tuple(range(16))
MAX_LENGTH = 3


def make_order4_world(seed: int) -> World:
    """Two order-4 permutations that do not commute.

    Built as a stimulus, not as a schema.  Names are shuffled.
    No claim is made here that the class rejects it or that no
    short word is an identity; both are measured below.
    """
    rng = np.random.default_rng(seed)
    names = [f"q{int(i)}" for i in rng.permutation(8)]

    def cycles(*rings: tuple[int, ...]) -> dict[int, int]:
        out: dict[int, int] = {}
        for ring in rings:
            for index, source in enumerate(ring):
                out[source] = ring[(index + 1) % len(ring)]
        return out

    generators = {
        "p": cycles((0, 1, 2, 3), (4, 5, 6, 7)),
        "q": cycles((0, 1, 4, 5), (2, 3, 6, 7)),
    }
    task = [Triple(names[source], relation, names[image])
            for relation, mapping in generators.items()
            for source, image in mapping.items()]
    return World("order4", list(names), ["p", "q"], list(names), [], task)


def _corrupt(triples: list[Triple], entities: list[str],
             n_edges: int) -> list[Triple]:
    """Retarget the first n edges in a stable order.

    The replacement is another entity.  The subject and relation
    stay, so the row is still a total function if it was one.
    """
    out = list(triples)
    order = sorted(range(len(out)),
                   key=lambda i: (out[i].relation, out[i].subject, out[i].obj))
    pool = sorted(set(entities))
    for edge in range(n_edges):
        index = order[edge]
        triple = out[index]
        replacement = next(entity for entity in pool if entity != triple.obj)
        out[index] = Triple(triple.subject, triple.relation, replacement)
    return out


def _one(world: World, seed: int, *, max_length: int,
         count_definitional: bool, observed: list[Triple]) -> dict:
    train, val, probe = split_three(
        world.task, seed, TRAIN_FRAC, VAL_FRAC)
    found = search_structure(
        train, val, probe, world.entities, seed=seed)
    scan = residual_scan(
        observed, world.entities, max_length=max_length,
        count_definitional=count_definitional)
    n = scan.n_entities
    half = (n + 1) // 2
    return {
        "accepted": bool(found.accepted),
        "abstain": all(item is None for item in found.predictions),
        "accuracy": found.test_accuracy,
        "full": scan.has_exact(n),
        "half": scan.has_exact(half),
        "best_verified": scan.best_verified,
        "shortest_half": scan.shortest(half),
        "best_total_holds": scan.best_total_holds,
        "n": n,
        "n_observed": len(observed),
    }


def _rate_table(rows: list[dict]) -> dict[str, float]:
    n = float(len(rows))
    return {
        "accepted": sum(row["accepted"] for row in rows) / n,
        "abstain": sum(row["abstain"] for row in rows) / n,
        "accuracy": sum(row["accuracy"] for row in rows) / n,
        "full": sum(row["full"] for row in rows) / n,
        "half": sum(row["half"] for row in rows) / n,
        "mean_best_verified":
            sum(row["best_verified"] for row in rows) / n,
        "mean_best_total_holds":
            sum(row["best_total_holds"] for row in rows) / n,
    }


def _worlds(maker: Callable[[int], World], seeds: tuple[int, ...]
            ) -> list[tuple[int, World]]:
    return [(seed, maker(seed)) for seed in seeds]


def _measure_family(maker: Callable[[int], World], *, full_map: bool,
                    max_length: int = MAX_LENGTH,
                    count_definitional: bool = False,
                    corrupt_edges: int = 0) -> dict[str, float]:
    rows = []
    for seed, world in _worlds(maker, SEEDS):
        train, val, _probe = split_three(
            world.task, seed, TRAIN_FRAC, VAL_FRAC)
        observed = list(world.task) if full_map else train + val
        if corrupt_edges:
            observed = _corrupt(observed, world.entities, corrupt_edges)
        rows.append(_one(
            world, seed, max_length=max_length,
            count_definitional=count_definitional, observed=observed))
    return _rate_table(rows)


def _fmt(value: float) -> str:
    return f"{value:5.3f}"


def _print_row(label: str, stats: dict[str, float]) -> None:
    print(
        f"{label:<22} "
        f"{_fmt(stats['accepted'])} "
        f"{_fmt(stats['abstain'])} "
        f"{_fmt(stats['accuracy'])} "
        f"{_fmt(stats['full'])} "
        f"{_fmt(stats['half'])} "
        f"{_fmt(stats['mean_best_verified'])} "
        f"{_fmt(stats['mean_best_total_holds'])}"
    )


def _header() -> None:
    print(
        f"{'condition':<22} {'accpt':>5} {'abstn':>5} "
        f"{'acc':>5} {'full':>5} {'half':>5} "
        f"{'verif':>5} {'holds':>5}"
    )


def main() -> None:
    random2 = lambda seed: make_random_maps(seed, n_relations=2)
    random3 = lambda seed: make_random_maps(seed, n_relations=3)
    families: list[tuple[str, Callable[[int], World]]] = [
        ("reflection", make_reflection_world),
        ("random2", random2),
        ("random3", random3),
        ("cycle", make_cycle_world),
        ("torus", make_torus_world),
        ("bitflip", make_bitflip_world),
        ("order4", make_order4_world),
    ]

    print("split train+val, length<=3, definitional cancellation excluded")
    print("full = defined on every entity; half = ceil(n/2) and zero failures")
    _header()
    for name, maker in families:
        _print_row(name, _measure_family(maker, full_map=False))

    print()
    print("complete map (upper bound; includes edges the split holds out)")
    _header()
    for name, maker in families:
        _print_row(name + "/fullmap", _measure_family(maker, full_map=True))

    print()
    print("length ablation on train+val")
    _header()
    for length in (1, 2, 3):
        for name, maker in (("reflection", make_reflection_world),
                            ("random2", random2),
                            ("order4", make_order4_world),
                            ("cycle", make_cycle_world)):
            stats = _measure_family(
                maker, full_map=False, max_length=length)
            _print_row(f"L{length}:{name}", stats)

    print()
    print("definitional cancellation put back, complete random2 maps")
    _header()
    _print_row(
        "defin:random2/full",
        _measure_family(random2, full_map=True, max_length=2,
                        count_definitional=True))
    _print_row(
        "nodef:random2/full",
        _measure_family(random2, full_map=True, max_length=2,
                        count_definitional=False))

    print()
    print("one and two retargeted edges, complete reflection maps")
    print("accepted/abstain/accuracy stay on the uncorrupted split")
    _header()
    for edges in (0, 1, 2):
        _print_row(
            f"corrupt{edges}:reflection",
            _measure_family(make_reflection_world, full_map=True,
                            corrupt_edges=edges))

    print()
    print("cycle seed 3, the split the class rejects")
    world = make_cycle_world(3)
    train, val, _probe = split_three(world.task, 3, TRAIN_FRAC, VAL_FRAC)
    for label, observed in (("train+val", train + val),
                            ("fullmap", list(world.task))):
        row = _one(world, 3, max_length=MAX_LENGTH,
                   count_definitional=False, observed=observed)
        print(
            f"  {label}: accepted={row['accepted']} "
            f"abstain={row['abstain']} accuracy={row['accuracy']:.3f} "
            f"full={row['full']} half={row['half']} "
            f"best_verified={row['best_verified']} "
            f"shortest_half={row['shortest_half']} "
            f"best_total_holds={row['best_total_holds']}/{row['n']}"
        )


if __name__ == "__main__":
    main()

"""Synthetic families held out from the structure searcher.

These generators are imported by evaluation and tests only.
``structure_search`` does not import this module and has no
branch on family names.  The families exist so a predictive
search can be scored on structures that the predeclared
block / single-cycle / composition schemas do not represent,
plus controls where no supported hypothesis should survive.

- ``bitflip``: regular action of (Z_2)^d.  Not cyclic: Z_{2^d}
  has a single element of order 2.
- ``torus``: translations on Z_w × Z_h with gcd(w, h) > 1, so
  the group is not cyclic.
- ``cycle``: a small ring.  Recoverable as Z_n, which is inside
  the searched class and inside the old cyclic schema.
- ``reflection``: rotation plus a reflection.  Non-abelian;
  the reflection is not a translation.  Unsupported.
- ``random_maps``: random entity-valued functions.  Unsupported.

Names are a shuffled labeling.  No ``type`` triples are
supplied.  This is still experimenter-designed structure, not
discovered semantics, and not evidence of general intelligence.
"""

from __future__ import annotations

import numpy as np

from .generalization import World
from .graph import Triple


def _names(rng: np.random.Generator, n: int, prefix: str) -> list[str]:
    return [f"{prefix}{i}" for i in rng.permutation(n)]


def make_bitflip_world(seed: int, dim: int = 3,
                       prefix: str = "b") -> World:
    """Elementary abelian 2-group: relation i flips bit i."""
    if dim < 2 or dim > 4:
        raise ValueError("dim must be 2, 3, or 4")
    n = 1 << dim
    rng = np.random.default_rng(seed)
    name_of = _names(rng, n, prefix)
    relations = [f"flip{i}" for i in range(dim)]
    task = []
    for code in range(n):
        for bit, relation in enumerate(relations):
            task.append(Triple(
                name_of[code], relation,
                name_of[code ^ (1 << bit)]))
    return World("bitflip", list(name_of), relations,
                 list(name_of), [], task)


def make_torus_world(seed: int, width: int = 4, height: int = 4,
                     prefix: str = "u") -> World:
    """Axis translations on a torus that is not a single cycle."""
    if width < 2 or height < 2:
        raise ValueError("torus axes must have length >= 2")
    if np.gcd(width, height) == 1:
        raise ValueError(
            "gcd(width, height) == 1 makes the torus cyclic; "
            "that would not be outside the old schema")
    rng = np.random.default_rng(seed)
    names = _names(rng, width * height, prefix)
    grid: dict[tuple[int, int], str] = {}
    k = 0
    for y in range(height):
        for x in range(width):
            grid[(x, y)] = names[k]
            k += 1
    relations = ["east", "north"]
    task = []
    for y in range(height):
        for x in range(width):
            here = grid[(x, y)]
            task.append(Triple(
                here, "east", grid[((x + 1) % width, y)]))
            task.append(Triple(
                here, "north", grid[(x, (y + 1) % height)]))
    return World("torus", names, relations, list(names), [], task)


def make_cycle_world(seed: int, n: int = 8,
                     prefix: str = "c") -> World:
    """Single cycle with two step relations.  Small Z_n control."""
    if n < 4:
        raise ValueError("cycle needs at least 4 entities")
    rng = np.random.default_rng(seed)
    order = _names(rng, n, prefix)
    relations = ["step1", "step2"]
    steps = {"step1": 1, "step2": 2}
    task = [Triple(order[i], relation,
                   order[(i + step) % n])
            for i in range(n)
            for relation, step in steps.items()]
    return World("cycle", order, relations, list(order), [], task)


def make_reflection_world(seed: int, n: int = 8,
                          prefix: str = "d") -> World:
    """Rotation and reflection.  Reflection is not a translation."""
    if n < 4 or n % 2:
        raise ValueError("reflection world needs an even n >= 4")
    rng = np.random.default_rng(seed)
    order = _names(rng, n, prefix)
    task = []
    for i, entity in enumerate(order):
        task.append(Triple(entity, "rot", order[(i + 1) % n]))
        task.append(Triple(entity, "refl", order[(-i) % n]))
    return World("reflection", order, ["rot", "refl"],
                 list(order), [], task)


def make_random_maps(seed: int, n: int = 8, n_relations: int = 3,
                     prefix: str = "z") -> World:
    """Independent random functions.  No shared structure."""
    rng = np.random.default_rng(seed + 17)
    names = _names(rng, n, prefix)
    relations = [f"f{i}" for i in range(n_relations)]
    task = []
    for relation in relations:
        images = rng.permutation(n)
        for i, entity in enumerate(names):
            task.append(Triple(entity, relation, names[int(images[i])]))
    return World("random_maps", names, relations, list(names), [], task)

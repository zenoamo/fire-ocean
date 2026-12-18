"""Exact RCRC round-trip, kept apart from hypothesis scores.

The verdict uses integer blocks, entropy-tape bytes, the tape
bit count, and the step count.  Feature tanh values are not
read.  A matching reservoir does not make a hypothesis true,
and a hypothesis score does not make the reservoir reversible.
"""

from __future__ import annotations

import numpy as np

from .reservoir import ReversibleChaosReservoir


EXACT_MATCH = "EXACT_MATCH"
MISMATCH = "MISMATCH"
INCOMPLETE = "INCOMPLETE"
UNMEASURED = "UNMEASURED"


def states_equal(before, after) -> bool:
    a0, b0, tape0 = before
    a1, b1, tape1 = after
    return bool(
        np.array_equal(a0, a1)
        and np.array_equal(b0, b1)
        and bytes(tape0[0]) == bytes(tape1[0])
        and int(tape0[1]) == int(tape1[1])
        and int(tape0[2]) == int(tape1[2])
    )


def roundtrip(*, seed: int = 0, steps: int = 3,
              n_per_block: int = 4) -> dict:
    inputs = np.random.default_rng(seed).normal(size=(steps, 2))
    reservoir = ReversibleChaosReservoir(
        n_per_block=n_per_block,
        input_dim=2,
        coupling="sparse",
        fan_in=2,
        seed=seed,
    )
    initial = reservoir.get_state()
    forward_finished = False
    reverse_finished = False
    restored = None
    try:
        reservoir.run(inputs)
        forward_finished = True
    except Exception as exc:
        return {
            "verdict": INCOMPLETE,
            "error": type(exc).__name__,
            "float_tolerance_used": False,
            "features_used": False,
            "hypothesis_score_used": False,
        }
    try:
        reservoir.reverse_run(inputs)
        reverse_finished = True
        restored = reservoir.get_state()
    except Exception as exc:
        return {
            "verdict": INCOMPLETE,
            "error": type(exc).__name__,
            "float_tolerance_used": False,
            "features_used": False,
            "hypothesis_score_used": False,
        }
    if not forward_finished or not reverse_finished or restored is None:
        verdict = UNMEASURED if initial is None else INCOMPLETE
    elif states_equal(initial, restored):
        verdict = EXACT_MATCH
    else:
        verdict = MISMATCH
    return {
        "verdict": verdict,
        "float_tolerance_used": False,
        "features_used": False,
        "hypothesis_score_used": False,
        "steps": steps,
        "n_per_block": n_per_block,
        "seed": seed,
    }

"""Reference contract for the reversible mix. Does not compile native code."""

from __future__ import annotations

import numpy as np

from ultra_manager.oku_kernels.reference.mix import forward, mismatched, reverse


def test_one_element_matches_the_hand_calculation():
    a = np.array([1], dtype=np.uint64)
    b = np.array([2], dtype=np.uint64)
    forward(a, b)
    assert int(b[0]) == 3
    assert int(a[0]) == 1 ^ ((3 << 7) | (3 >> 57))
    reverse(a, b)
    assert int(a[0]) == 1 and int(b[0]) == 2


def test_roundtrip_matches_on_a_non_multiple_of_four():
    rng_a = np.arange(5, dtype=np.uint64) + np.uint64(9)
    rng_b = np.arange(5, dtype=np.uint64) * np.uint64(17) + np.uint64(3)
    original_a = rng_a.copy()
    original_b = rng_b.copy()
    forward(rng_a, rng_b)
    reverse(rng_a, rng_b)
    assert mismatched(rng_a, rng_b, original_a, original_b) == 0

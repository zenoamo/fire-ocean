"""Reference kernel and safe native-backend probing."""

from __future__ import annotations

import numpy as np

from ultra_manager.oku_kernels.loader import BackendUnavailable, KernelLoader
from ultra_manager.oku_kernels.reference.mix import forward, mismatched, random_state, reverse


def test_reference_matches_the_hand_calculation_and_round_trips():
    a = np.array([1], dtype=np.uint64)
    b = np.array([2], dtype=np.uint64)
    forward(a, b)
    assert int(b[0]) == 3
    assert int(a[0]) == 1 ^ ((3 << 7) | (3 >> 57))
    reverse(a, b)
    assert (int(a[0]), int(b[0])) == (1, 2)
    state_a, state_b = random_state(5, 11)
    original_a, original_b = state_a.copy(), state_b.copy()
    forward(state_a, state_b)
    reverse(state_a, state_b)
    assert mismatched(state_a, state_b, original_a, original_b) == 0


def test_probe_never_raises_and_native_matches_reference_when_present():
    loader = KernelLoader()
    status = loader.probe()
    assert status["reference"].available is True
    for name in ("cpp", "avx2", "asm"):
        assert name in status
        if not status[name].available:
            assert status[name].reason
            continue
        base_a, base_b = random_state(7, 19)
        ref_a, ref_b = base_a.copy(), base_b.copy()
        native_a, native_b = base_a.copy(), base_b.copy()
        forward(ref_a, ref_b)
        kernel = loader.get(name)
        kernel.forward(native_a, native_b)
        assert mismatched(native_a, native_b, ref_a, ref_b) == 0
        kernel.reverse(native_a, native_b)
        assert mismatched(native_a, native_b, base_a, base_b) == 0
    try:
        loader.get("missing")
    except BackendUnavailable as exc:
        assert "missing" in str(exc) or "unavailable" in str(exc)
    else:
        raise AssertionError("missing backend was returned")

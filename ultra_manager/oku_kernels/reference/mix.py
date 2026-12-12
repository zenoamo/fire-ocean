"""NumPy reference for the reversible uint64 mix.

Forward::

    b = b + a          (mod 2**64)
    a = a xor rotl(b, 7)

Reverse applies the xor first, then subtracts the restored ``a``.
Both steps wrap like uint64. This kernel is not the Fire Ocean reservoir.
"""

from __future__ import annotations

import numpy as np


class KernelInputError(ValueError):
    """Arrays are the wrong shape or dtype for the mix."""


def check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise KernelInputError("a and b must be numpy arrays")
    if a.dtype != np.uint64 or b.dtype != np.uint64:
        raise KernelInputError("a and b must be uint64")
    if a.shape != b.shape or a.ndim != 1:
        raise KernelInputError("a and b must be 1-D and the same length")
    if a.shape[0] < 1:
        raise KernelInputError("length must be positive")
    if not a.flags.writeable or not b.flags.writeable:
        raise KernelInputError("a and b must be writeable")
    if not a.flags.c_contiguous or not b.flags.c_contiguous:
        raise KernelInputError("a and b must be contiguous")


def rotl7(values: np.ndarray) -> np.ndarray:
    return np.bitwise_or(np.left_shift(values, np.uint64(7)), np.right_shift(values, np.uint64(57)))


def forward(a: np.ndarray, b: np.ndarray) -> None:
    check_pair(a, b)
    b += a
    a ^= rotl7(b)


def reverse(a: np.ndarray, b: np.ndarray) -> None:
    check_pair(a, b)
    a ^= rotl7(b)
    b -= a


def random_state(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise KernelInputError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    a = np.frombuffer(rng.bytes(8 * n), dtype=np.uint64).copy()
    b = np.frombuffer(rng.bytes(8 * n), dtype=np.uint64).copy()
    return a, b


def mismatched(left_a: np.ndarray, left_b: np.ndarray, right_a: np.ndarray, right_b: np.ndarray) -> int:
    return int(np.count_nonzero(left_a != right_a) + np.count_nonzero(left_b != right_b))

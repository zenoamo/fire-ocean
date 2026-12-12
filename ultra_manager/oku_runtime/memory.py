"""Byte budget checked before a kernel is entered.

``estimate_mix`` is a model of the two uint64 vectors. It is not a
measurement of allocator overhead.
"""

from __future__ import annotations


class BudgetExceeded(MemoryError):
    """The estimated operand bytes are above the configured budget."""


class MemoryBudget:
    def __init__(self, limit_bytes: int) -> None:
        if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes < 1:
            raise ValueError("memory budget must be a positive integer")
        self.limit_bytes = limit_bytes
        self.ceiling_bytes = limit_bytes

    def estimate_mix(self, n: int) -> int:
        return int(n) * 8 * 2

    def require(self, nbytes: int) -> None:
        if nbytes > self.limit_bytes:
            raise BudgetExceeded(
                f"estimated {nbytes} bytes exceeds the memory budget {self.limit_bytes}"
            )

    def set_limit(self, limit_bytes: int) -> None:
        if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes < 1:
            raise ValueError("memory budget must be a positive integer")
        if limit_bytes > self.ceiling_bytes:
            raise BudgetExceeded(
                f"refusing to raise the budget from {self.ceiling_bytes} to {limit_bytes}"
            )
        self.limit_bytes = limit_bytes

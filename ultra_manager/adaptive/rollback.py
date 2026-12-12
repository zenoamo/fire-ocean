"""Restore the configuration saved before an apply.

If the saved document does not hash back to the recorded value, the
controller halts instead of continuing with an unknown configuration.
"""

from __future__ import annotations

import copy

from ultra_manager.oku_runtime.identity import configuration_hash


class RollbackError(RuntimeError):
    """The previous configuration cannot be restored."""


class RollbackManager:
    def __init__(self) -> None:
        self._stack: list[tuple[str, dict]] = []
        self.records: list[dict] = []
        self.halted = False
        self.count = 0

    def save(self, document: dict) -> str:
        snapshot = copy.deepcopy(document)
        digest = configuration_hash(snapshot)
        self._stack.append((digest, snapshot))
        return digest

    def restore(self) -> dict:
        if self.halted:
            raise RollbackError("rollback already failed; processing is stopped")
        if not self._stack:
            self.halted = True
            self.records.append({"ok": False, "reason": "no snapshot was saved"})
            raise RollbackError("rollback cannot restore a configuration; processing is stopped")
        digest, document = self._stack.pop()
        actual = configuration_hash(document)
        if actual != digest:
            self.halted = True
            self.records.append({"ok": False, "reason": "snapshot hash mismatch", "expected": digest, "actual": actual})
            raise RollbackError("rollback snapshot hash mismatch; processing is stopped")
        self.count += 1
        self.records.append({"ok": True, "configuration_hash": digest})
        return copy.deepcopy(document)

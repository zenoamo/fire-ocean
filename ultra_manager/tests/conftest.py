"""Shared manager fixture. Each test gets its own process-local manager."""

from __future__ import annotations

import pytest

from ultra_manager import UltraManager


@pytest.fixture
def started() -> UltraManager:
    manager = UltraManager.from_default()
    manager.start()
    manager.register_node("worker-a")
    yield manager
    if manager.state == "running":
        manager.stop()

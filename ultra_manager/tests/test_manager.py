"""Lifecycle and configuration."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pytest

from ultra_manager import UltraManager
from ultra_manager.core.lifecycle import Lifecycle, LifecycleError
from ultra_manager.core.manager import ConfigError, load_config


def test_default_config_stays_local():
    config = load_config()
    assert config["transport"] == "local"
    assert config["external_network"] is False
    assert config["mdo"]["mode"] == "proposal_only"
    assert config["mdo"]["apply_changes"] is False
    assert config["runtime"]["require_validation"] is True
    assert "reference" in config["kernel_order"]


def test_external_network_is_rejected():
    with pytest.raises(ConfigError, match="external_network"):
        UltraManager.from_default({"external_network": True})


def test_non_local_transport_is_rejected():
    with pytest.raises(ConfigError, match="transport"):
        UltraManager.from_default({"transport": "tcp"})


def test_start_stop_and_second_start(started: UltraManager):
    assert started.state == "running"
    with pytest.raises(LifecycleError):
        started.start()
    started.stop()
    assert started.state == "stopped"
    with pytest.raises(LifecycleError):
        started.submit("reversible_mix", {"n": 4, "seed": 0})


def test_lifecycle_rejects_a_skip():
    life = Lifecycle()
    with pytest.raises(LifecycleError):
        life.transition("running")


def test_python_sources_compile():
    root = Path(__file__).resolve().parents[1]
    sources = [path for path in root.rglob("*.py")]
    assert sources
    for path in sources:
        py_compile.compile(str(path), doraise=True)

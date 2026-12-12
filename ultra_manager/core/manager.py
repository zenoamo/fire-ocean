"""Load the default configuration and own one coordinator."""

from __future__ import annotations

import json
from pathlib import Path

from ultra_manager.core.coordinator import Coordinator
from ultra_manager.core.lifecycle import LifecycleError
from ultra_manager.tasks.dispatcher import DuplicateTaskError


class ConfigError(ValueError):
    """The configuration is not safe to start."""


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "default.json"


def _merge(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ConfigError("config must be an object")
    if config.get("transport") != "local":
        raise ConfigError("transport must be local")
    if config.get("external_network") is not False:
        raise ConfigError("external_network must be false")
    timeout = config.get("heartbeat_timeout_s")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ConfigError("heartbeat_timeout_s must be positive")
    for key in ("max_queue", "memory_budget_bytes", "max_elements"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{key} must be a positive integer")
    order = config.get("kernel_order")
    if not isinstance(order, list) or "reference" not in order:
        raise ConfigError("kernel_order must include reference")
    mdo = config.get("mdo")
    if not isinstance(mdo, dict) or mdo.get("mode") != "proposal_only":
        raise ConfigError("mdo.mode must be proposal_only")
    if not isinstance(mdo.get("apply_changes"), bool):
        raise ConfigError("mdo.apply_changes must be a boolean")
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or runtime.get("require_validation") is not True:
        raise ConfigError("runtime.require_validation must be true")
    _validate_adaptive(config.get("adaptive"))
    _validate_distributed(config.get("distributed"), external_locked=config.get("external_network") is False)
    _validate_perception(config.get("perception"))


def _validate_perception(section: object) -> None:
    if section is None:
        return
    if not isinstance(section, dict):
        raise ConfigError("perception must be an object")
    if section.get("external_models") not in (None, False) or section.get("external_network") not in (None, False):
        raise ConfigError("perception external access must stay disabled")
    for key in ("max_chars", "max_nodes", "max_edges", "memory_budget_bytes", "max_bytes", "batch_chars"):
        if key not in section:
            continue
        value = section[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"perception.{key} must be a positive integer")


def _validate_adaptive(section: object) -> None:
    if section is None:
        return
    if not isinstance(section, dict):
        raise ConfigError("adaptive must be an object")
    mode = section.get("mode", "proposal_only")
    if mode not in ("proposal_only", "validate_only", "shadow", "controlled_apply"):
        raise ConfigError("adaptive.mode is not recognized")
    allow = section.get("allow_controlled_apply", False)
    if not isinstance(allow, bool):
        raise ConfigError("adaptive.allow_controlled_apply must be a boolean")
    if mode == "controlled_apply" and allow is not True:
        raise ConfigError("controlled_apply requires allow_controlled_apply")
    repeats = section.get("min_repeats", 5)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ConfigError("adaptive.min_repeats must be a positive integer")


def _validate_distributed(section: object, *, external_locked: bool) -> None:
    if section is None:
        return
    if not isinstance(section, dict):
        raise ConfigError("distributed must be an object")
    transport = section.get("transport", "inprocess")
    if transport not in ("inprocess", "local_process", "tcp"):
        raise ConfigError("distributed.transport is not recognized")
    enabled = section.get("tcp_enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("distributed.tcp_enabled must be a boolean")
    allow = section.get("allowlist", ["127.0.0.1"])
    if not isinstance(allow, list) or not allow or not all(isinstance(item, str) for item in allow):
        raise ConfigError("distributed.allowlist must be a list of hosts")
    if enabled and external_locked:
        for host in allow:
            if host not in ("127.0.0.1", "::1"):
                raise ConfigError("tcp allowlist must be loopback while external_network is false")


def load_config(path: Path | None = None, overrides: dict | None = None) -> dict:
    source = default_config_path() if path is None else Path(path)
    try:
        config = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read config: {exc}") from exc
    if overrides:
        config = _merge(config, overrides)
    validate_config(config)
    return config


class UltraManager:
    def __init__(self, config: dict) -> None:
        validate_config(config)
        self.config = config
        self.coordinator = Coordinator(config)

    @classmethod
    def from_default(cls, overrides: dict | None = None, path: Path | None = None) -> "UltraManager":
        return cls(load_config(path, overrides))

    def start(self) -> None:
        self.coordinator.start()

    def stop(self) -> None:
        self.coordinator.stop()

    def register_node(self, node_id: str, *, role: str = "worker", capabilities: list[str] | None = None) -> dict:
        return self.coordinator.register_node(
            node_id,
            role=role,
            capabilities=["reference"] if capabilities is None else capabilities,
        )

    def stop_node(self, node_id: str) -> dict:
        return self.coordinator.stop_node(node_id)

    def submit(self, op: str, payload: dict, *, task_id: str | None = None) -> dict:
        return self.coordinator.submit(op, payload, task_id=task_id)

    def health(self) -> dict:
        return self.coordinator.health()

    def metrics(self) -> dict:
        coordinator = self.coordinator
        return coordinator.metrics.snapshot(
            queue_depth=coordinator.queue.depth(),
            message_count=coordinator.transport.sent,
            message_bytes=coordinator.transport.bytes,
            memory_budget_bytes=coordinator.runtime.memory.limit_bytes,
        )

    def restore(self, path: Path) -> dict:
        return self.coordinator.restore(path)

    @property
    def state(self) -> str:
        return self.coordinator.lifecycle.state


__all__ = ["ConfigError", "DuplicateTaskError", "LifecycleError", "UltraManager", "load_config"]

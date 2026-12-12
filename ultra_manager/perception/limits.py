"""Resource caps. External models and network stay off."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


DEFAULTS = {
    "schema_version": "1",
    "enabled": True,
    "external_models": False,
    "external_network": False,
    "max_chars": 100_000,
    "max_bytes": 2_000_000,
    "max_nodes": 1_000,
    "max_edges": 2_000,
    "timeout_s": 2.0,
    "memory_budget_bytes": 8_388_608,
    "batch_chars": 8_000,
    "extraction_method": "upl-rules",
    "extraction_version": "1",
}


def configuration_hash(document: dict) -> str:
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_yaml(text: str) -> dict:
    found: dict[str, object] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("---"):
            continue
        if ":" not in line:
            raise ValueError(f"cannot read config line {raw!r}")
        key, value = line.split(":", 1)
        found[key.strip()] = _scalar(value.strip())
    return found


def load_default(path: Path | None = None) -> dict:
    source = Path(__file__).resolve().parent / "config" / "default.yaml" if path is None else Path(path)
    loaded = load_yaml(source.read_text(encoding="utf-8"))
    merged = dict(DEFAULTS)
    merged.update(loaded)
    if merged.get("external_models") is not False or merged.get("external_network") is not False:
        raise ValueError("perception external access must stay disabled")
    return merged


def _scalar(value: str) -> object:
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if "." in value:
        try:
            return float(value)
        except ValueError:
            return value
    try:
        return int(value)
    except ValueError:
        return value

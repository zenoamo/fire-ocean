"""Stable SHA-256 of a configuration document.

The hash identifies a configuration. It is not a measurement.
"""

from __future__ import annotations

import hashlib
import json


def configuration_hash(document: dict) -> str:
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def runtime_document(config: dict) -> dict:
    mdo = config.get("mdo") if isinstance(config.get("mdo"), dict) else {}
    adaptive = config.get("adaptive") if isinstance(config.get("adaptive"), dict) else {}
    return {
        "transport": config.get("transport"),
        "external_network": config.get("external_network"),
        "max_queue": config.get("max_queue"),
        "memory_budget_bytes": config.get("memory_budget_bytes"),
        "max_elements": config.get("max_elements"),
        "kernel_order": list(config.get("kernel_order") or []),
        "mdo_mode": mdo.get("mode"),
        "mdo_apply_changes": mdo.get("apply_changes"),
        "adaptive_mode": adaptive.get("mode", "proposal_only"),
        "allow_controlled_apply": adaptive.get("allow_controlled_apply", False),
    }

"""Dataset cards, content hashes, and split leakage checks."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path


REQUIRED_FIELDS = (
    "dataset_id",
    "version",
    "split",
    "source",
    "annotation_schema_version",
    "content_hash",
    "annotation_status",
    "cases",
)
SPLITS = ("train", "dev", "eval", "stress", "calibration")


def content_hash(document: dict) -> str:
    body = {key: value for key, value in document.items() if key != "content_hash"}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_dataset(path: Path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_dataset(document)
    if errors:
        raise ValueError("; ".join(errors))
    return document


def validate_dataset(document: dict) -> list[str]:
    errors = []
    for field in REQUIRED_FIELDS:
        if field not in document:
            errors.append(f"missing {field}")
    if errors:
        return errors
    if document["split"] not in SPLITS:
        errors.append(f"unknown split {document['split']}")
    if not isinstance(document["cases"], list):
        errors.append("cases must be a list")
        return errors
    seen = set()
    texts = set()
    for case in document["cases"]:
        if "id" not in case or "text" not in case:
            errors.append("a case is missing id or text")
            continue
        if case["id"] in seen:
            errors.append(f"duplicate case id {case['id']}")
        seen.add(case["id"])
        key = comparison_key(case["text"])
        if key in texts:
            errors.append(f"duplicate case text {case['id']}")
        texts.add(key)
    digest = content_hash(document)
    if digest != document["content_hash"]:
        errors.append("content_hash does not match the document")
    return errors


def comparison_key(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return " ".join(normalized.split())


def find_leakage(documents: list[dict]) -> list[dict]:
    exact: dict[str, list[str]] = {}
    normalized: dict[str, list[str]] = {}
    for document in documents:
        label = f"{document.get('dataset_id')}:{document.get('split')}"
        for case in document.get("cases", []):
            exact.setdefault(case["text"], []).append(f"{label}:{case['id']}")
            normalized.setdefault(comparison_key(case["text"]), []).append(f"{label}:{case['id']}")
    found = []
    for kind, groups in (("exact", exact), ("normalized", normalized)):
        for key, members in groups.items():
            splits = {item.split(":")[1] for item in members}
            if len(members) > 1 and len(splits) > 1:
                found.append({"kind": kind, "cases": members, "text": key})
    return found


def datasets_in(directory: Path) -> list[dict]:
    folder = Path(directory)
    return [load_dataset(path) for path in sorted(folder.glob("*.json"))]

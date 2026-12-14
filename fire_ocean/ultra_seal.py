"""Ultra Seal (ウルトラシール): sealed-evaluation management layer.

Sibling to Ultra Manager.  Ultra Manager controls how a system runs;
Ultra Seal controls how a *sealed evaluation set* may be touched, so
that measured performance cannot quietly become tuned performance.

Implemented levels (see docs/ultra-seal.md):

- Lv1 hash commitment: a manifest of per-file SHA-256 hashes plus an
  aggregate hash.  The manifest contains no sealed content and is
  safe to publish; publishing it *before* an evaluation proves the
  set was not substituted afterwards.
- Lv3 access discipline: every manifest verification and evaluation
  attempt is appended to a hash-chained ledger, evaluations consume
  a finite budget (adaptive-overfitting guard: even aggregate-only
  results leak information when queried repeatedly), and evaluator
  output is sanitized to numbers and short category labels only.

Not implemented here: encryption (Lv2) and third-party custody (Lv4).
Ultra Seal cannot stop someone who already has filesystem access from
reading the sealed set; it makes access visible, countable, and
tamper-evident, and it keeps case content out of every artifact it
produces.

Standard library only.  No sealed content is ever printed, logged, or
embedded by this module: manifests carry relative paths, sizes, and
hashes; ledger entries carry aggregate numbers and short labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_BUDGET",
    "AggregateRejected",
    "BudgetExceeded",
    "Ledger",
    "LedgerTampered",
    "ManifestMismatch",
    "UltraSealError",
    "create_manifest",
    "load_manifest",
    "record_backfilled_evaluation",
    "run_sealed_evaluation",
    "sanitize_aggregate",
    "save_manifest",
    "verify_manifest",
    "verify_seal",
]

DEFAULT_BUDGET = 10
MANIFEST_FORMAT = "ultra-seal-manifest-v1"
LEDGER_FORMAT = "ultra-seal-ledger-v1"
_GENESIS_HASH = "0" * 64

# Aggregate schema limits.  Numbers and short category labels only;
# anything sentence-like is rejected as potential case content.
_MAX_KEYS = 128
_MAX_DEPTH = 2
_MAX_LIST = 128
_MAX_KEY_LEN = 64
_MAX_LABEL_LEN = 24
_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
# Sentence punctuation / quotation marks mark text, not a label.
_LABEL_FORBIDDEN = set("。、！？「」『』\n\r\t")
_SEAL_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


class UltraSealError(Exception):
    """Base class for Ultra Seal refusals."""


class BudgetExceeded(UltraSealError):
    """Evaluation budget for this seal is exhausted."""


class ManifestMismatch(UltraSealError):
    """Sealed directory does not match its manifest."""


class AggregateRejected(UltraSealError):
    """Evaluator output violates the aggregate-only schema."""


class LedgerTampered(UltraSealError):
    """Ledger hash chain does not verify."""


def _now_iso(now: datetime | str | None = None) -> str:
    if now is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(now, datetime):
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now.isoformat()
    return str(now)


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Lv1: seal manifest (hash commitment)
# ---------------------------------------------------------------------------

def _sealed_files(sealed_dir: Path) -> list[Path]:
    """All regular files under sealed_dir, sorted by relative path.

    ``__pycache__`` directories and ``.pyc`` files are excluded (they
    are build artifacts, not sealed content).  Symlinks are refused:
    a sealed set must not point outside itself.
    """
    if not sealed_dir.is_dir():
        raise UltraSealError(f"sealed directory not found: {sealed_dir}")
    files: list[Path] = []
    for path in sorted(sealed_dir.rglob("*")):
        rel = path.relative_to(sealed_dir)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise UltraSealError(
                f"symlink inside sealed directory refused: {rel.as_posix()}"
            )
        if path.is_file():
            files.append(path)
    if not files:
        raise UltraSealError(f"sealed directory contains no files: {sealed_dir}")
    return files


def _aggregate_hash(file_entries: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in file_entries:
        digest.update(
            f"{entry['path']}\0{entry['bytes']}\0{entry['sha256']}\n".encode()
        )
    return digest.hexdigest()


def create_manifest(
    sealed_dir: str | Path,
    seal_id: str | None = None,
    *,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Create a content-free hash manifest for a sealed directory.

    The manifest carries relative paths, byte sizes, and SHA-256
    hashes only -- never file content -- so it is safe to publish.
    """
    sealed_dir = Path(sealed_dir)
    entries = []
    total_bytes = 0
    for path in _sealed_files(sealed_dir):
        size = path.stat().st_size
        total_bytes += size
        entries.append(
            {
                "path": path.relative_to(sealed_dir).as_posix(),
                "bytes": size,
                "sha256": _sha256_file(path),
            }
        )
    aggregate = _aggregate_hash(entries)
    if seal_id is None:
        seal_id = f"seal-{aggregate[:12]}"
    if not _SEAL_ID_RE.match(seal_id):
        raise UltraSealError(f"invalid seal_id label: {seal_id!r}")
    manifest = {
        "format": MANIFEST_FORMAT,
        "seal_id": seal_id,
        "created_at": _now_iso(now),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
        "aggregate_sha256": aggregate,
    }
    manifest["manifest_sha256"] = _sha256_bytes(_canonical_json(manifest))
    return manifest


def save_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return path


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) \
            or manifest.get("format") != MANIFEST_FORMAT:
        raise UltraSealError(f"not an Ultra Seal manifest: {path}")
    return manifest


def verify_manifest(
    manifest: Mapping[str, Any], sealed_dir: str | Path
) -> dict[str, Any]:
    """Check a sealed directory against its manifest.

    Returns relative paths that differ (mismatched / missing / added);
    never returns content.  ``ok`` is True only on an exact match,
    including the aggregate hash and the manifest's own hash.
    """
    sealed_dir = Path(sealed_dir)
    expected = {e["path"]: e for e in manifest.get("files", [])}
    actual: dict[str, dict[str, Any]] = {}
    for path in _sealed_files(sealed_dir):
        rel = path.relative_to(sealed_dir).as_posix()
        actual[rel] = {
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    mismatched = sorted(
        rel
        for rel in expected.keys() & actual.keys()
        if expected[rel]["sha256"] != actual[rel]["sha256"]
        or expected[rel]["bytes"] != actual[rel]["bytes"]
    )
    missing = sorted(expected.keys() - actual.keys())
    added = sorted(actual.keys() - expected.keys())
    aggregate_match = (
        _aggregate_hash([actual[k] for k in sorted(actual)])
        == manifest.get("aggregate_sha256")
    )
    core = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    manifest_hash_ok = _sha256_bytes(_canonical_json(core)) == manifest.get(
        "manifest_sha256"
    )
    ok = (
        not mismatched
        and not missing
        and not added
        and aggregate_match
        and manifest_hash_ok
    )
    return {
        "ok": ok,
        "seal_id": manifest.get("seal_id"),
        "checked_files": len(actual),
        "mismatched": mismatched,
        "missing": missing,
        "added": added,
        "aggregate_match": aggregate_match,
        "manifest_hash_ok": manifest_hash_ok,
    }


# ---------------------------------------------------------------------------
# Aggregate-only output schema
# ---------------------------------------------------------------------------

def _check_label(value: str, where: str) -> str:
    if len(value) > _MAX_LABEL_LEN:
        raise AggregateRejected(
            f"{where}: string of {len(value)} chars exceeds label limit "
            f"{_MAX_LABEL_LEN}; aggregate output must not carry text"
        )
    if any(ch in _LABEL_FORBIDDEN for ch in value):
        raise AggregateRejected(
            f"{where}: string contains sentence punctuation; "
            "only short category labels are allowed"
        )
    return value


def _sanitize_value(value: Any, where: str, depth: int) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AggregateRejected(f"{where}: non-finite number rejected")
        return value
    if isinstance(value, str):
        return _check_label(value, where)
    if isinstance(value, (list, tuple)):
        if len(value) > _MAX_LIST:
            raise AggregateRejected(f"{where}: list exceeds {_MAX_LIST} items")
        return [
            _sanitize_value(item, f"{where}[{i}]", depth + 1)
            for i, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if depth >= _MAX_DEPTH:
            raise AggregateRejected(f"{where}: nesting deeper than {_MAX_DEPTH}")
        return _sanitize_mapping(value, where, depth + 1)
    raise AggregateRejected(
        f"{where}: type {type(value).__name__} not allowed in aggregate output"
    )


def _sanitize_mapping(
    mapping: Mapping[str, Any], where: str, depth: int
) -> dict[str, Any]:
    if len(mapping) > _MAX_KEYS:
        raise AggregateRejected(f"{where}: more than {_MAX_KEYS} keys")
    clean = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise AggregateRejected(
                f"{where}: key {key!r} is not a short ASCII label"
            )
        clean[key] = _sanitize_value(value, f"{where}.{key}", depth)
    return clean


def sanitize_aggregate(obj: Any) -> dict[str, Any]:
    """Validate evaluator output against the aggregate-only schema.

    Allowed: a dict whose keys are short ASCII labels and whose values
    are finite numbers, booleans, None, short category labels
    (<= 24 chars, no sentence punctuation), or bounded lists / nested
    dicts of the same.  Long strings, nested text fields, bytes, and
    arbitrary objects raise :class:`AggregateRejected`.  This is a
    leak-discipline check, not a proof: a determined evaluator could
    encode information in numbers, which is exactly why evaluations
    are also budget-limited and ledger-recorded.
    """
    if not isinstance(obj, Mapping):
        raise AggregateRejected("aggregate output must be a dict")
    return _sanitize_mapping(obj, "aggregate", 0)


def _check_short_label(value: str, what: str) -> str:
    if not isinstance(value, str) or not _SEAL_ID_RE.match(value):
        raise UltraSealError(f"invalid {what} label: {value!r}")
    return value


# ---------------------------------------------------------------------------
# Lv3: hash-chained ledger (budget + access log)
# ---------------------------------------------------------------------------

class Ledger:
    """Append-only JSONL ledger with a SHA-256 hash chain.

    Each entry records the previous entry's hash; editing, deleting,
    or reordering history breaks :meth:`verify_chain`.  The ledger
    holds two entry kinds: ``evaluation`` (consumes budget) and
    ``access`` (manifest verifications and refused attempts).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def verify_chain(self) -> dict[str, Any]:
        """Recompute the hash chain; report the first broken entry."""
        entries = self.entries()
        prev = _GENESIS_HASH
        for index, entry in enumerate(entries):
            if entry.get("prev_hash") != prev:
                return {"ok": False, "entries": len(entries),
                        "broken_at": index}
            core = {k: v for k, v in entry.items() if k != "entry_hash"}
            if _sha256_bytes(_canonical_json(core)) != entry.get("entry_hash"):
                return {"ok": False, "entries": len(entries),
                        "broken_at": index}
            prev = entry["entry_hash"]
        return {"ok": True, "entries": len(entries), "broken_at": None}

    def evaluation_count(self, seal_id: str) -> int:
        return sum(
            1
            for entry in self.entries()
            if entry.get("kind") == "evaluation"
            and entry.get("seal_id") == seal_id
        )

    def _append(self, entry: dict[str, Any]) -> dict[str, Any]:
        entries = self.entries()
        entry = dict(entry)
        entry["format"] = LEDGER_FORMAT
        entry["index"] = len(entries)
        entry["prev_hash"] = (
            entries[-1]["entry_hash"] if entries else _GENESIS_HASH
        )
        entry["entry_hash"] = _sha256_bytes(_canonical_json(entry))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
            )
        return entry

    def log_access(
        self,
        *,
        seal_id: str,
        action: str,
        outcome: str,
        manifest_hash: str | None = None,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        return self._append(
            {
                "kind": "access",
                "timestamp": _now_iso(now),
                "seal_id": seal_id,
                "action": _check_short_label(action, "action"),
                "outcome": _check_short_label(outcome, "outcome"),
                "manifest_hash": manifest_hash,
            }
        )

    def record_evaluation(
        self,
        *,
        seal_id: str,
        manifest_hash: str | None,
        evaluator_label: str,
        aggregate: dict[str, Any] | None,
        outcome: str = "completed",
        backfilled: bool = False,
        timestamp: datetime | str | None = None,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        run_index = self.evaluation_count(seal_id) + 1
        entry = {
            "kind": "evaluation",
            "timestamp": _now_iso(timestamp if timestamp is not None else now),
            "recorded_at": _now_iso(now),
            "seal_id": seal_id,
            "manifest_hash": manifest_hash,
            "evaluator": _check_short_label(evaluator_label, "evaluator"),
            "run_index": run_index,
            "outcome": _check_short_label(outcome, "outcome"),
            "backfilled": bool(backfilled),
            "aggregate": aggregate,
        }
        return self._append(entry)


def _require_intact_chain(ledger: Ledger) -> None:
    result = ledger.verify_chain()
    if not result["ok"]:
        raise LedgerTampered(
            f"ledger hash chain broken at entry {result['broken_at']} "
            f"({ledger.path}); refusing to extend a tampered ledger"
        )


# ---------------------------------------------------------------------------
# Sealed evaluation runner
# ---------------------------------------------------------------------------

def verify_seal(
    manifest: Mapping[str, Any],
    sealed_dir: str | Path,
    ledger_path: str | Path | None = None,
    *,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Verify a seal, logging the attempt (success or failure)."""
    result = verify_manifest(manifest, sealed_dir)
    if ledger_path is not None:
        ledger = Ledger(ledger_path)
        _require_intact_chain(ledger)
        ledger.log_access(
            seal_id=str(manifest.get("seal_id")),
            action="verify",
            outcome="manifest_ok" if result["ok"] else "manifest_mismatch",
            manifest_hash=manifest.get("manifest_sha256"),
            now=now,
        )
    return result


def run_sealed_evaluation(
    sealed_dir: str | Path,
    evaluator_fn: Callable[[Path], Mapping[str, Any]],
    *,
    manifest: Mapping[str, Any],
    ledger_path: str | Path,
    budget: int = DEFAULT_BUDGET,
    evaluator_label: str = "evaluator",
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Run one budgeted, aggregate-only sealed evaluation.

    Order of operations is part of the discipline:

    1. Ledger chain must verify (tampered ledger -> refuse).
    2. Manifest must match the sealed directory (mismatch -> refuse,
       access logged, budget untouched: evaluator never ran).
    3. Budget must remain (exhausted -> refuse, access logged).
    4. ``evaluator_fn(sealed_dir)`` runs.  From this point the sealed
       set has been accessed, so the run consumes budget even if the
       evaluator raises or its output is rejected by sanitization.
    5. Output is sanitized to numbers / short labels, recorded in the
       ledger, and returned.
    """
    if budget < 1:
        raise UltraSealError("budget must be at least 1")
    _check_short_label(evaluator_label, "evaluator")
    seal_id = str(manifest.get("seal_id"))
    manifest_hash = manifest.get("manifest_sha256")
    ledger = Ledger(ledger_path)
    _require_intact_chain(ledger)

    result = verify_manifest(manifest, sealed_dir)
    ledger.log_access(
        seal_id=seal_id,
        action="evaluate",
        outcome="manifest_ok" if result["ok"] else "manifest_mismatch",
        manifest_hash=manifest_hash,
        now=now,
    )
    if not result["ok"]:
        raise ManifestMismatch(
            "sealed directory does not match manifest "
            f"(mismatched={result['mismatched']}, "
            f"missing={result['missing']}, added={result['added']}); "
            "evaluation refused, budget untouched"
        )

    used = ledger.evaluation_count(seal_id)
    if used >= budget:
        ledger.log_access(
            seal_id=seal_id,
            action="evaluate",
            outcome="refused_budget",
            manifest_hash=manifest_hash,
            now=now,
        )
        raise BudgetExceeded(
            f"evaluation budget exhausted for seal {seal_id}: "
            f"{used}/{budget} runs used. Repeated aggregate queries "
            "leak information (adaptive overfitting); raising the "
            "budget is a deliberate, recorded decision, not a default."
        )

    try:
        raw = evaluator_fn(Path(sealed_dir))
    except Exception:
        ledger.record_evaluation(
            seal_id=seal_id,
            manifest_hash=manifest_hash,
            evaluator_label=evaluator_label,
            aggregate=None,
            outcome="evaluator_error",
            now=now,
        )
        raise
    try:
        aggregate = sanitize_aggregate(raw)
    except AggregateRejected:
        ledger.record_evaluation(
            seal_id=seal_id,
            manifest_hash=manifest_hash,
            evaluator_label=evaluator_label,
            aggregate=None,
            outcome="rejected_output",
            now=now,
        )
        raise
    entry = ledger.record_evaluation(
        seal_id=seal_id,
        manifest_hash=manifest_hash,
        evaluator_label=evaluator_label,
        aggregate=aggregate,
        outcome="completed",
        now=now,
    )
    return {
        "seal_id": seal_id,
        "run_index": entry["run_index"],
        "budget": budget,
        "budget_remaining": budget - entry["run_index"],
        "manifest_hash": manifest_hash,
        "aggregate": aggregate,
        "ledger_entry_hash": entry["entry_hash"],
    }


def record_backfilled_evaluation(
    ledger_path: str | Path,
    *,
    manifest: Mapping[str, Any],
    evaluator_label: str,
    aggregate: Mapping[str, Any],
    timestamp: datetime | str,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Record an evaluation that already happened before Ultra Seal.

    Marked ``backfilled`` so history is honest about when the ledger
    started.  Refuses a second backfill for the same seal.
    """
    seal_id = str(manifest.get("seal_id"))
    ledger = Ledger(ledger_path)
    _require_intact_chain(ledger)
    for entry in ledger.entries():
        if (
            entry.get("kind") == "evaluation"
            and entry.get("seal_id") == seal_id
            and entry.get("backfilled")
        ):
            raise UltraSealError(
                f"backfilled evaluation already recorded for seal {seal_id}"
            )
    return ledger.record_evaluation(
        seal_id=seal_id,
        manifest_hash=manifest.get("manifest_sha256"),
        evaluator_label=evaluator_label,
        aggregate=sanitize_aggregate(aggregate),
        outcome="completed",
        backfilled=True,
        timestamp=timestamp,
        now=now,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ultra_seal",
        description="Ultra Seal: hash commitment + budgeted, "
        "aggregate-only sealed evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="create a seal manifest")
    p_manifest.add_argument("sealed_dir")
    p_manifest.add_argument("--seal-id", default=None)
    p_manifest.add_argument("--out", default=None)

    p_verify = sub.add_parser("verify", help="verify a sealed directory")
    p_verify.add_argument("manifest")
    p_verify.add_argument("sealed_dir")
    p_verify.add_argument("--ledger", default=None)

    p_chain = sub.add_parser("chain", help="verify a ledger hash chain")
    p_chain.add_argument("ledger")

    args = parser.parse_args(argv)
    if args.command == "manifest":
        manifest = create_manifest(args.sealed_dir, seal_id=args.seal_id)
        if args.out:
            save_manifest(manifest, args.out)
        print(json.dumps(
            {k: manifest[k] for k in (
                "seal_id", "file_count", "total_bytes",
                "aggregate_sha256", "manifest_sha256")},
            indent=2))
        return 0
    if args.command == "verify":
        result = verify_seal(
            load_manifest(args.manifest), args.sealed_dir,
            ledger_path=args.ledger)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["ok"] else 1
    if args.command == "chain":
        result = Ledger(args.ledger).verify_chain()
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())

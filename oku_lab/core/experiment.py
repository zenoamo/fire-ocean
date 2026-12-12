"""Experiment identity and result export.

JSON and CSV are the phase-1 record. A SQLite store is a later phase;
these files are the reproducible artifact for a run.
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_experiment_id(now: datetime | None = None) -> str:
    """Return an id unique to this process and clock reading.

    The timestamp is UTC. The suffix is random so two ids created in the
    same microsecond still differ.
    """
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"oku-{stamp}-{uuid.uuid4().hex[:12]}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def build_envelope(
    *,
    benchmark_name: str,
    configuration: dict,
    system: dict,
    measured_sources: dict,
) -> dict:
    gpu = system.get("gpu") or {}
    git = system.get("git") or {}
    diff = git.get("diff") or {}
    started_at = utc_now_iso()
    return {
        "schema_version": 1,
        "product": "OKU",
        "product_name": "億 / OKU",
        "phase": 1,
        "experiment_id": new_experiment_id(),
        "timestamp": started_at,
        "started_at": started_at,
        "finished_at": None,
        "oku_version": system.get("oku_version"),
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "git_changed_file_count": git.get("changed_file_count"),
        "git_diff_sha256": diff.get("sha256"),
        "repository_version": system.get("repository_version"),
        "python_version": system.get("python_version"),
        "numpy_version": system.get("numpy_version"),
        "operating_system": system.get("operating_system"),
        "cpu_model": system.get("cpu_model"),
        "gpu_model": gpu.get("name"),
        "gpu_compute_used": False,
        "compute_backend": "numpy",
        "benchmark_name": benchmark_name,
        "benchmark_configuration": configuration,
        "measured_sources": measured_sources,
        "reproducibility": {
            "python": system.get("python"),
            "os": system.get("os"),
            "cpu": system.get("cpu"),
            "numpy_version": system.get("numpy_version"),
            "compute_backend": "numpy",
            "gpu_compute_used": False,
            "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty"),
            "git_changed_files": git.get("changed_files"),
            "git_changed_file_count": git.get("changed_file_count"),
            "git_changed_files_truncated": git.get("changed_files_truncated"),
            "git_diff_sha256": diff.get("sha256"),
            "git_diff_note": diff.get("note"),
            "git_diff_omitted_reason": diff.get("omitted_reason"),
            "profile_sha256": configuration.get("profile_sha256"),
            "configuration_snapshot": "benchmark_configuration",
            "started_at": started_at,
            "finished_at": None,
        },
        "system": system,
        "cases": [],
    }


def _json_default(obj: object):
    module = type(obj).__module__
    name = type(obj).__name__
    if module == "numpy":
        if name.startswith("int"):
            return int(obj)
        if name.startswith("float"):
            return float(obj)
        if name == "bool_":
            return bool(obj)
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def export_json(result: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    )
    path.write_text(payload + "\n", encoding="utf-8")
    return path


CSV_COLUMNS = [
    "experiment_id",
    "timestamp",
    "git_commit",
    "git_dirty",
    "benchmark_name",
    "status",
    "abort_stage",
    "abort_reason",
    "n_per_block",
    "total_reservoir_nodes",
    "node_count",
    "coupling_mode",
    "steps",
    "repeats",
    "warmup_runs",
    "random_seed",
    "input_dim",
    "init_time_median_s",
    "forward_time_median_s",
    "forward_time_mean_s",
    "forward_time_stdev_s",
    "forward_ms_per_step_median",
    "forward_steps_per_s_median",
    "reverse_time_median_s",
    "reverse_steps_per_s_median",
    "tape_bits_median",
    "tape_bits_per_node_per_step_median",
    "tape_bits_per_block_node_per_step_median",
    "peak_rss_bytes",
    "rss_delta_bytes",
    "estimated_peak_bytes",
    "exact_reversal_passed",
    "exact_reversal_success_rate",
    "compute_backend",
    "gpu_compute_used",
    "started_at",
    "finished_at",
    "git_diff_sha256",
    "git_changed_file_count",
]


def _median(block: dict | None, *path: str):
    current = block
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _csv_row(result: dict, case: dict) -> dict:
    forward = case.get("forward")
    reverse = case.get("reverse")
    tape = case.get("entropy_tape")
    peak = case.get("peak_memory")
    model = (case.get("memory_estimate") or {}).get("model") or {}
    reversal = case.get("exact_reversal")
    row = {
        "experiment_id": result.get("experiment_id"),
        "timestamp": result.get("timestamp"),
        "git_commit": result.get("git_commit"),
        "git_dirty": result.get("git_dirty"),
        "benchmark_name": result.get("benchmark_name"),
        "status": case.get("status"),
        "abort_stage": case.get("abort_stage"),
        "abort_reason": case.get("abort_reason"),
        "n_per_block": case.get("n_per_block"),
        "total_reservoir_nodes": case.get("total_reservoir_nodes"),
        "node_count": case.get("node_count"),
        "coupling_mode": case.get("coupling_mode"),
        "steps": case.get("steps"),
        "repeats": case.get("repeats"),
        "warmup_runs": case.get("warmup_runs"),
        "random_seed": case.get("random_seed"),
        "input_dim": case.get("input_dim"),
        "init_time_median_s": _median(case.get("initialization_time_s"), "summary", "median"),
        "forward_time_median_s": _median(forward, "execution_time_s", "summary", "median"),
        "forward_time_mean_s": _median(forward, "execution_time_s", "summary", "mean"),
        "forward_time_stdev_s": _median(forward, "execution_time_s", "summary", "stdev"),
        "forward_ms_per_step_median": _median(forward, "milliseconds_per_step", "summary", "median"),
        "forward_steps_per_s_median": _median(forward, "steps_per_second", "summary", "median"),
        "reverse_time_median_s": _median(reverse, "execution_time_s", "summary", "median"),
        "reverse_steps_per_s_median": _median(reverse, "steps_per_second", "summary", "median"),
        "tape_bits_median": _median(tape, "total_bits", "summary", "median"),
        "tape_bits_per_node_per_step_median": _median(
            tape, "bits_per_node_per_step", "summary", "median"
        ),
        "tape_bits_per_block_node_per_step_median": _median(
            tape, "bits_per_block_node_per_step", "summary", "median"
        ),
        "peak_rss_bytes": None if not isinstance(peak, dict) else peak.get("peak_rss_bytes"),
        "rss_delta_bytes": None if not isinstance(peak, dict) else peak.get("rss_delta_bytes"),
        "estimated_peak_bytes": model.get("estimated_peak_bytes"),
        "exact_reversal_passed": None if not isinstance(reversal, dict) else reversal.get("passed"),
        "exact_reversal_success_rate": None
        if not isinstance(reversal, dict)
        else reversal.get("success_rate"),
        "compute_backend": case.get("compute_backend"),
        "gpu_compute_used": case.get("gpu_compute_used"),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "git_diff_sha256": result.get("git_diff_sha256"),
        "git_changed_file_count": result.get("git_changed_file_count"),
    }
    return {key: _cell(row[key]) for key in CSV_COLUMNS}


def export_csv(result: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for case in result.get("cases") or []:
            writer.writerow(_csv_row(result, case))
    return path

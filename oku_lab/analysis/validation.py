"""Checks for a reservoir measurement record.

A failing check is returned as an issue. The record is not rewritten.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from oku_lab.core.experiment import _csv_row


@dataclass(frozen=True)
class Issue:
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


_PUBLISHED = (
    "forward",
    "reverse",
    "initialization_time_s",
    "entropy_tape",
    "exact_reversal",
    "peak_memory",
)


def validate_experiment(record: dict, *, prefix: str = "record") -> list[Issue]:
    issues: list[Issue] = []
    if not isinstance(record, dict):
        return [Issue(prefix, "record must be an object")]
    if record.get("kind") == "oku_analysis":
        return [Issue(prefix, "this file is an analysis report, not a measurement record")]
    _require_str(record, "experiment_id", prefix, issues)
    _require_str(record, "timestamp", prefix, issues)
    _require_str(record, "benchmark_name", prefix, issues)
    if record.get("compute_backend") != "numpy":
        issues.append(Issue(f"{prefix}.compute_backend", "compute backend must be numpy"))
    if record.get("gpu_compute_used") is not False:
        issues.append(Issue(f"{prefix}.gpu_compute_used", "gpu_compute_used must be false"))
    if record.get("schema_version") not in (None, 1):
        issues.append(Issue(f"{prefix}.schema_version", "schema_version must be 1"))
    if record.get("phase") not in (None, 1):
        issues.append(Issue(f"{prefix}.phase", "measurement phase must be 1"))
    cases = record.get("cases")
    if not isinstance(cases, list):
        issues.append(Issue(f"{prefix}.cases", "cases must be a list"))
        return issues
    counts: dict[str, int] = {}
    seen_ids = set()
    experiment_id = record.get("experiment_id")
    if isinstance(experiment_id, str):
        seen_ids.add(experiment_id)
    for index, case in enumerate(cases):
        case_path = f"{prefix}.cases[{index}]"
        if not isinstance(case, dict):
            issues.append(Issue(case_path, "case must be an object"))
            continue
        status = case.get("status")
        counts[str(status)] = counts.get(str(status), 0) + 1
        _validate_case(case, case_path, issues)
    declared = record.get("case_status_counts")
    if declared is not None and declared != counts:
        issues.append(
            Issue(
                f"{prefix}.case_status_counts",
                f"counts {declared} do not match cases {counts}",
            )
        )
    return issues


def _validate_case(case: dict, path: str, issues: list[Issue]) -> None:
    status = case.get("status")
    if status not in ("completed", "aborted", "error"):
        issues.append(Issue(f"{path}.status", f"unexpected status {status!r}"))
        return
    n_per_block = case.get("n_per_block")
    if isinstance(n_per_block, bool) or not isinstance(n_per_block, int) or n_per_block < 1:
        issues.append(Issue(f"{path}.n_per_block", "n_per_block must be a positive integer"))
    elif case.get("node_count") != 2 * n_per_block:
        issues.append(Issue(f"{path}.node_count", "node_count must be 2 * n_per_block"))
    elif case.get("total_reservoir_nodes") not in (None, 2 * n_per_block):
        issues.append(Issue(f"{path}.total_reservoir_nodes", "total_reservoir_nodes must be 2 * n_per_block"))
    if case.get("coupling_mode") not in ("dense", "sparse"):
        issues.append(Issue(f"{path}.coupling_mode", "coupling_mode must be dense or sparse"))
    for key in ("steps", "repeats"):
        value = case.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            issues.append(Issue(f"{path}.{key}", f"{key} must be a positive integer"))
    if case.get("compute_backend") not in (None, "numpy"):
        issues.append(Issue(f"{path}.compute_backend", "compute backend must be numpy"))
    if case.get("gpu_compute_used") not in (None, False):
        issues.append(Issue(f"{path}.gpu_compute_used", "gpu_compute_used must be false"))
    if status == "completed":
        _validate_completed(case, path, issues)
    elif status == "aborted":
        _validate_aborted(case, path, issues)
    else:
        for key in _PUBLISHED:
            if case.get(key) is not None:
                issues.append(Issue(f"{path}.{key}", "an error case must not publish measurements"))


def _validate_completed(case: dict, path: str, issues: list[Issue]) -> None:
    steps = case.get("steps")
    repeats = case.get("repeats")
    if not isinstance(steps, int) or not isinstance(repeats, int):
        return
    for key in _PUBLISHED:
        if not isinstance(case.get(key), dict):
            issues.append(Issue(f"{path}.{key}", "a completed case must publish this measurement"))
    forward = case.get("forward")
    reverse = case.get("reverse")
    if isinstance(forward, dict):
        _validate_timing(forward, steps, repeats, f"{path}.forward", issues)
    if isinstance(reverse, dict):
        _validate_timing(reverse, steps, repeats, f"{path}.reverse", issues)
    _validate_single(case.get("initialization_time_s"), f"{path}.initialization_time_s", issues)
    _validate_tape(case, path, issues)
    _validate_reversal(case, path, issues)
    _validate_memory(case, path, issues)


def _validate_aborted(case: dict, path: str, issues: list[Issue]) -> None:
    reason = case.get("abort_reason")
    if not isinstance(reason, str) or not reason.strip():
        issues.append(Issue(f"{path}.abort_reason", "an aborted case needs a reason"))
    stage = case.get("abort_stage")
    if stage == "runtime":
        for key in ("forward", "reverse", "entropy_tape"):
            if case.get(key) is not None:
                issues.append(Issue(f"{path}.{key}", "a runtime abort must not publish an unfinished series"))
        if isinstance(case.get("initialization_time_s"), dict):
            _validate_single(case.get("initialization_time_s"), f"{path}.initialization_time_s", issues)
        if isinstance(case.get("peak_memory"), dict):
            _validate_memory(case, path, issues)
    else:
        for key in _PUBLISHED:
            if case.get(key) is not None:
                issues.append(Issue(f"{path}.{key}", "an aborted case must not publish this measurement"))
        if stage == "preflight" and case.get("raw_result") is not None:
            issues.append(Issue(f"{path}.raw_result", "a preflight abort must not contain raw measurements"))
    estimate = ((case.get("memory_estimate") or {}).get("model") or {}).get("estimated_peak_bytes")
    if isinstance(estimate, bool) or not isinstance(estimate, (int, float)) or estimate < 0:
        issues.append(Issue(f"{path}.memory_estimate", "estimated peak bytes must be a non-negative number"))


def _validate_timing(block: dict, steps: int, repeats: int, path: str, issues: list[Issue]) -> None:
    elapsed = block.get("execution_time_s")
    if not isinstance(elapsed, dict):
        issues.append(Issue(path, "execution_time_s is missing"))
        return
    values = elapsed.get("values")
    summary = elapsed.get("summary")
    if not isinstance(values, list) or len(values) != repeats:
        issues.append(Issue(f"{path}.execution_time_s.values", "value count must equal repeats"))
        return
    if not isinstance(summary, dict) or summary.get("count") != repeats:
        issues.append(Issue(f"{path}.execution_time_s.summary", "summary count must equal repeats"))
        return
    _validate_summary_shape(summary, f"{path}.execution_time_s.summary", issues)
    if any((not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0) for value in values):
        issues.append(Issue(f"{path}.execution_time_s.values", "elapsed times must be non-negative"))
        return
    milliseconds = block.get("milliseconds_per_step")
    rates = block.get("steps_per_second")
    if not isinstance(milliseconds, dict) or not isinstance(rates, dict):
        issues.append(Issue(path, "derived timing blocks are missing"))
        return
    for label, derived in (("milliseconds_per_step", milliseconds), ("steps_per_second", rates)):
        derived_summary = derived.get("summary")
        if isinstance(derived_summary, dict) and "count" in derived_summary:
            _validate_summary_shape(derived_summary, f"{path}.{label}.summary", issues)
    ms_values = milliseconds.get("values")
    rate_values = rates.get("values")
    if not isinstance(ms_values, list) or not isinstance(rate_values, list):
        issues.append(Issue(path, "derived timing values are missing"))
        return
    if len(ms_values) != repeats or len(rate_values) != repeats:
        issues.append(Issue(path, "derived timing length must equal repeats"))
        return
    for elapsed_s, ms, rate in zip(values, ms_values, rate_values):
        expected_ms = float(elapsed_s) * 1000.0 / steps
        if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isclose(float(ms), expected_ms, rel_tol=1e-6, abs_tol=1e-9):
            issues.append(Issue(path, "milliseconds_per_step does not match elapsed time and steps"))
            break
        if float(elapsed_s) == 0:
            if rate is not None:
                issues.append(Issue(path, "steps_per_second must be null when elapsed time is zero"))
                break
        elif not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isclose(float(rate), steps / float(elapsed_s), rel_tol=1e-6, abs_tol=1e-9):
            issues.append(Issue(path, "steps_per_second does not match elapsed time and steps"))
            break


def _validate_single(block: object, path: str, issues: list[Issue]) -> None:
    if not isinstance(block, dict):
        return
    summary = block.get("summary")
    values = block.get("values")
    if not isinstance(summary, dict) or summary.get("count") != 1 or summary.get("stdev") is not None:
        issues.append(Issue(path, "initialization is one observation and its stdev must be null"))
    if not isinstance(values, list) or len(values) != 1:
        issues.append(Issue(f"{path}.values", "initialization must contain one value"))
    elif isinstance(values[0], (int, float)) and not isinstance(values[0], bool) and values[0] < 0:
        issues.append(Issue(f"{path}.values", "initialization time must be non-negative"))


def _validate_summary_shape(summary: dict, path: str, issues: list[Issue]) -> None:
    count = summary.get("count")
    stdev = summary.get("stdev")
    if isinstance(count, int) and count < 2:
        if stdev is not None:
            issues.append(Issue(path, "stdev must be null when fewer than two observations exist"))
    elif isinstance(count, int) and count >= 2:
        if isinstance(stdev, bool) or not isinstance(stdev, (int, float)) or stdev < 0:
            issues.append(Issue(path, "stdev must be a non-negative number when two or more observations exist"))
    median = summary.get("median")
    minimum = summary.get("minimum")
    maximum = summary.get("maximum")
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (median, minimum, maximum)):
        if not minimum <= median <= maximum:
            issues.append(Issue(path, "median must lie between minimum and maximum"))


def _validate_tape(case: dict, path: str, issues: list[Issue]) -> None:
    tape = case.get("entropy_tape")
    if not isinstance(tape, dict):
        return
    steps = case.get("steps")
    n_per_block = case.get("n_per_block")
    repeats = case.get("repeats")
    total = tape.get("total_bits")
    per_node = tape.get("bits_per_node_per_step")
    per_block = tape.get("bits_per_block_node_per_step")
    if not all(isinstance(block, dict) for block in (total, per_node, per_block)):
        issues.append(Issue(f"{path}.entropy_tape", "tape series are missing"))
        return
    bits = total.get("values")
    node_values = per_node.get("values")
    block_values = per_block.get("values")
    if not all(isinstance(values, list) and len(values) == repeats for values in (bits, node_values, block_values)):
        issues.append(Issue(f"{path}.entropy_tape", "tape series length must equal repeats"))
        return
    if not isinstance(n_per_block, int) or not isinstance(steps, int):
        return
    total_nodes = 2 * n_per_block
    for raw, per_node_value, per_block_value in zip(bits, node_values, block_values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw < 0:
            issues.append(Issue(f"{path}.entropy_tape.total_bits", "tape bits must be non-negative"))
            return
        expected_node = float(raw) / (total_nodes * steps)
        expected_block = float(raw) / (n_per_block * steps)
        if not math.isclose(float(per_node_value), expected_node, rel_tol=1e-6, abs_tol=1e-9):
            issues.append(
                Issue(
                    f"{path}.entropy_tape.bits_per_node_per_step",
                    "value does not match tape_bits / (total_reservoir_nodes * steps)",
                )
            )
            return
        if not math.isclose(float(per_block_value), expected_block, rel_tol=1e-6, abs_tol=1e-9):
            issues.append(
                Issue(
                    f"{path}.entropy_tape.bits_per_block_node_per_step",
                    "value does not match tape_bits / (n_per_block * steps)",
                )
            )
            return
    node_derivation = str(per_node.get("derivation") or "")
    block_derivation = str(per_block.get("derivation") or "")
    if "total_reservoir_nodes" not in node_derivation:
        issues.append(Issue(f"{path}.entropy_tape.bits_per_node_per_step", "denominator must name total_reservoir_nodes"))
    if "n_per_block" not in block_derivation:
        issues.append(Issue(f"{path}.entropy_tape.bits_per_block_node_per_step", "denominator must name n_per_block"))


def _validate_reversal(case: dict, path: str, issues: list[Issue]) -> None:
    reversal = case.get("exact_reversal")
    if not isinstance(reversal, dict):
        return
    repeats = case.get("repeats")
    passed = reversal.get("passed")
    flags = reversal.get("per_repeat")
    if not isinstance(passed, bool):
        issues.append(Issue(f"{path}.exact_reversal.passed", "passed must be a boolean"))
        return
    if not isinstance(flags, list):
        issues.append(Issue(f"{path}.exact_reversal.per_repeat", "per_repeat must be a list"))
        return
    if reversal.get("requested_repeats") != repeats:
        issues.append(Issue(f"{path}.exact_reversal.requested_repeats", "requested_repeats must equal repeats"))
    successes = sum(1 for flag in flags if flag is True)
    if reversal.get("finished_repeats") != len(flags):
        issues.append(Issue(f"{path}.exact_reversal.finished_repeats", "finished_repeats must match per_repeat"))
    if reversal.get("successes") != successes:
        issues.append(Issue(f"{path}.exact_reversal.successes", "successes must match per_repeat"))
    if passed:
        if successes != repeats or len(flags) != repeats or any(flag is not True for flag in flags):
            issues.append(Issue(f"{path}.exact_reversal.passed", "passed requires every requested repeat to match"))
        rate = reversal.get("success_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isclose(float(rate), 1.0, abs_tol=1e-12):
            issues.append(Issue(f"{path}.exact_reversal.success_rate", "a passed reversal has success_rate 1"))
    else:
        rate = reversal.get("success_rate")
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= float(rate) <= 1):
            issues.append(Issue(f"{path}.exact_reversal.success_rate", "success_rate must lie in [0, 1]"))


def _validate_memory(case: dict, path: str, issues: list[Issue]) -> None:
    peak = case.get("peak_memory")
    if isinstance(peak, dict):
        peak_rss = peak.get("peak_rss_bytes")
        baseline = peak.get("baseline_rss_bytes")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 for value in (peak_rss, baseline)):
            issues.append(Issue(f"{path}.peak_memory", "RSS samples must be non-negative"))
        elif peak.get("rss_delta_bytes") != peak_rss - baseline:
            issues.append(Issue(f"{path}.peak_memory.rss_delta_bytes", "rss_delta_bytes must be peak minus baseline"))
        if peak.get("kind") != "measured":
            issues.append(Issue(f"{path}.peak_memory.kind", "peak RSS kind must be measured"))
    model = (case.get("memory_estimate") or {}).get("model") or {}
    estimated = model.get("estimated_peak_bytes")
    if isinstance(estimated, bool) or not isinstance(estimated, (int, float)) or estimated < 0:
        issues.append(Issue(f"{path}.memory_estimate", "estimated peak bytes must be a non-negative number"))
    elif model.get("kind") != "estimated":
        issues.append(Issue(f"{path}.memory_estimate.kind", "preflight peak kind must be estimated"))


def _require_str(record: dict, key: str, prefix: str, issues: list[Issue]) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        issues.append(Issue(f"{prefix}.{key}", f"{key} must be a non-empty string"))


def _cells_equal(expected: object, actual: str) -> bool:
    if expected is None or expected == "":
        return actual == ""
    if isinstance(expected, bool):
        return actual == ("true" if expected else "false")
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            got = float(actual)
        except ValueError:
            return False
        return math.isclose(float(expected), got, rel_tol=1e-9, abs_tol=1e-9)
    return str(expected) == actual


def validate_csv_against_json(record: dict, csv_path: Path) -> list[Issue]:
    issues: list[Issue] = []
    prefix = str(csv_path)
    try:
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError as exc:
        return [Issue(prefix, str(exc))]
    cases = record.get("cases")
    if not isinstance(cases, list):
        return [Issue(prefix, "JSON cases are missing")]
    if len(rows) != len(cases):
        issues.append(Issue(prefix, f"CSV has {len(rows)} rows and JSON has {len(cases)} cases"))
        return issues
    for index, (case, row) in enumerate(zip(cases, rows)):
        expected = _csv_row(record, case)
        for column in fieldnames:
            if column not in expected:
                issues.append(Issue(f"{prefix} row {index}", f"unexpected column {column}"))
                continue
            if not _cells_equal(expected[column], row[column]):
                issues.append(
                    Issue(
                        f"{prefix} row {index}.{column}",
                        f"CSV {row[column]!r} does not match JSON {expected[column]!r}",
                    )
                )
    return issues


def duplicate_id_issues(records: list[tuple[str, dict]]) -> list[Issue]:
    seen: dict[str, str] = {}
    issues = []
    for label, record in records:
        experiment_id = record.get("experiment_id") if isinstance(record, dict) else None
        if not isinstance(experiment_id, str):
            continue
        if experiment_id in seen:
            issues.append(Issue(label, f"duplicate experiment_id {experiment_id}; also in {seen[experiment_id]}"))
        else:
            seen[experiment_id] = label
    return issues

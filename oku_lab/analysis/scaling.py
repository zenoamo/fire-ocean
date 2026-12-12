"""Scaling summaries for a reservoir measurement record.

Series list every completed case. Efficiency ratios are computed only
inside a group that shares coupling, step count, repeats, warmup,
seed, input size, reservoir parameters, and backend. Estimated memory
stays labeled as estimated.
"""

from __future__ import annotations

import json
from collections import defaultdict

from oku_lab.analysis.statistics import describe_summary


CONDITION_FIELDS = (
    "coupling_mode",
    "steps",
    "repeats",
    "warmup_runs",
    "random_seed",
    "input_dim",
    "fan_in",
    "reservoir_parameters",
    "compute_backend",
)

TAPE_DEFINITIONS = {
    "bits_per_node_per_step": "tape_bits / (total_reservoir_nodes * steps), total_reservoir_nodes = 2 * n_per_block",
    "bits_per_block_node_per_step": "tape_bits / (n_per_block * steps)",
}

EFFICIENCY_DEFINITION = {
    "reference": "smallest n_per_block in the group",
    "node_ratio": "n / n_ref",
    "time_ratio": "median_time(n) / median_time(n_ref)",
    "linear_scaling_ratio": (
        "time_ratio / node_ratio. A value of 1 means time grew in proportion to node count. "
        "This is a descriptive ratio, not a complexity result."
    ),
    "quadratic_scaling_ratio": (
        "time_ratio / node_ratio^2. A value of 1 means time grew with the square of node count. "
        "This is a descriptive ratio, not a complexity result."
    ),
    "throughput_retention": (
        "(steps_per_second(n) / steps_per_second(n_ref)) * node_ratio. "
        "A value of 1 means throughput fell in proportion to the node-count increase."
    ),
    "compared_only_when": list(CONDITION_FIELDS),
}


def _median_of(block: dict | None) -> float | None:
    if not isinstance(block, dict):
        return None
    summary = block.get("summary")
    if not isinstance(summary, dict):
        return None
    value = summary.get("median")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _summary_of(block: dict | None) -> dict | None:
    if not isinstance(block, dict):
        return None
    summary = block.get("summary")
    return summary if isinstance(summary, dict) else None


def _measured(value: float | None) -> dict:
    return {"kind": "measured", "value": value}


def _estimated(value: float | None) -> dict:
    return {"kind": "estimated", "value": value}


def _derived(value: float | None, derivation: str, note: str | None = None) -> dict:
    body = {"kind": "derived", "value": value, "derivation": derivation}
    if note:
        body["note"] = note
    return body


def _ratio(numerator: float | None, denominator: float | None, derivation: str) -> dict:
    if numerator is None or denominator is None:
        return _derived(None, derivation, "missing input")
    if denominator == 0:
        return _derived(None, derivation, "denominator is zero; ratio omitted")
    return _derived(numerator / denominator, derivation)


def condition_key(case: dict, *, include_coupling: bool = True) -> str:
    payload = {
        "steps": case.get("steps"),
        "repeats": case.get("repeats"),
        "warmup_runs": case.get("warmup_runs"),
        "random_seed": case.get("random_seed"),
        "input_dim": case.get("input_dim"),
        "fan_in": case.get("fan_in"),
        "reservoir_parameters": case.get("reservoir_parameters"),
        "compute_backend": case.get("compute_backend"),
    }
    if include_coupling:
        payload["coupling_mode"] = case.get("coupling_mode")
    return json.dumps(payload, sort_keys=True, default=str)


def _point(case: dict) -> dict:
    forward = case.get("forward") if isinstance(case.get("forward"), dict) else {}
    reverse = case.get("reverse") if isinstance(case.get("reverse"), dict) else {}
    tape = case.get("entropy_tape") if isinstance(case.get("entropy_tape"), dict) else {}
    peak = case.get("peak_memory") if isinstance(case.get("peak_memory"), dict) else None
    model = (case.get("memory_estimate") or {}).get("model") or {}
    estimated = model.get("estimated_peak_bytes")
    peak_rss = None if peak is None else peak.get("peak_rss_bytes")
    return {
        "n_per_block": case.get("n_per_block"),
        "total_reservoir_nodes": case.get("total_reservoir_nodes"),
        "node_count": case.get("node_count"),
        "coupling_mode": case.get("coupling_mode"),
        "steps": case.get("steps"),
        "repeats": case.get("repeats"),
        "warmup_runs": case.get("warmup_runs"),
        "random_seed": case.get("random_seed"),
        "input_dim": case.get("input_dim"),
        "forward_time_s": _measured(_median_of(forward.get("execution_time_s"))),
        "reverse_time_s": _measured(_median_of(reverse.get("execution_time_s"))),
        "forward_steps_per_second": _derived(
            _median_of(forward.get("steps_per_second")),
            "median of steps / forward elapsed_s",
        ),
        "initialization_time_s": _measured(_median_of(case.get("initialization_time_s"))),
        "peak_rss_bytes": _measured(None if peak_rss is None else float(peak_rss)),
        "estimated_peak_bytes": _estimated(None if estimated is None else float(estimated)),
        "tape_bits": _measured(_median_of(tape.get("total_bits"))),
        "bits_per_node_per_step": _derived(
            _median_of(tape.get("bits_per_node_per_step")),
            TAPE_DEFINITIONS["bits_per_node_per_step"],
        ),
        "bits_per_block_node_per_step": _derived(
            _median_of(tape.get("bits_per_block_node_per_step")),
            TAPE_DEFINITIONS["bits_per_block_node_per_step"],
        ),
        "exact_reversal_passed": (case.get("exact_reversal") or {}).get("passed")
        if isinstance(case.get("exact_reversal"), dict)
        else None,
    }


def _efficiency_pair(reference: dict, other: dict) -> dict:
    n_ref = reference["n_per_block"]
    n_other = other["n_per_block"]
    node_ratio = _ratio(n_other, n_ref, "n / n_ref")
    pairs = {}
    for name in ("forward_time_s", "reverse_time_s", "initialization_time_s"):
        time_ratio = _ratio(other[name]["value"], reference[name]["value"], f"{name}(n) / {name}(n_ref)")
        linear = _ratio(
            time_ratio["value"],
            node_ratio["value"],
            "time_ratio / node_ratio",
        )
        quadratic = None
        if time_ratio["value"] is not None and node_ratio["value"] not in (None, 0):
            quadratic = _derived(
                time_ratio["value"] / (node_ratio["value"] ** 2),
                "time_ratio / node_ratio^2",
            )
        else:
            quadratic = _derived(None, "time_ratio / node_ratio^2", "missing input")
        pairs[name] = {
            "time_ratio": time_ratio,
            "linear_scaling_ratio": linear,
            "quadratic_scaling_ratio": quadratic,
        }
    throughput = _ratio(
        other["forward_steps_per_second"]["value"],
        reference["forward_steps_per_second"]["value"],
        "steps_per_second(n) / steps_per_second(n_ref)",
    )
    if throughput["value"] is None or node_ratio["value"] is None:
        retention = _derived(None, "(steps_per_second ratio) * node_ratio", "missing input")
    else:
        retention = _derived(
            throughput["value"] * node_ratio["value"],
            "(steps_per_second ratio) * node_ratio",
        )
    return {
        "n_per_block": n_other,
        "n_ref": n_ref,
        "node_ratio": node_ratio,
        "time": pairs,
        "forward_throughput_ratio": throughput,
        "forward_throughput_retention": retention,
        "tape_bits_ratio": _ratio(other["tape_bits"]["value"], reference["tape_bits"]["value"], "tape_bits(n) / tape_bits(n_ref)"),
        "bits_per_node_per_step": {
            "reference": reference["bits_per_node_per_step"],
            "case": other["bits_per_node_per_step"],
            "definition": TAPE_DEFINITIONS["bits_per_node_per_step"],
        },
        "bits_per_block_node_per_step": {
            "reference": reference["bits_per_block_node_per_step"],
            "case": other["bits_per_block_node_per_step"],
            "definition": TAPE_DEFINITIONS["bits_per_block_node_per_step"],
        },
    }


def _singleton_reason() -> str:
    return (
        "No other completed case shares coupling_mode, steps, repeats, warmup_runs, "
        "random_seed, input_dim, fan_in, reservoir_parameters, and compute_backend. "
        "A scaling ratio was not computed."
    )


def _dense_sparse_row(dense: dict, sparse: dict) -> dict:
    def time_ratio(name: str) -> dict:
        return _ratio(dense[name]["value"], sparse[name]["value"], f"dense {name} / sparse {name}")

    return {
        "n_per_block": dense["n_per_block"],
        "steps": dense["steps"],
        "repeats": dense["repeats"],
        "warmup_runs": dense["warmup_runs"],
        "forward_time_ratio_dense_over_sparse": time_ratio("forward_time_s"),
        "reverse_time_ratio_dense_over_sparse": time_ratio("reverse_time_s"),
        "initialization_time_ratio_dense_over_sparse": time_ratio("initialization_time_s"),
        "peak_rss_bytes": {"dense": dense["peak_rss_bytes"], "sparse": sparse["peak_rss_bytes"]},
        "estimated_peak_bytes": {
            "dense": dense["estimated_peak_bytes"],
            "sparse": sparse["estimated_peak_bytes"],
        },
        "bits_per_node_per_step": {
            "definition": TAPE_DEFINITIONS["bits_per_node_per_step"],
            "dense": dense["bits_per_node_per_step"],
            "sparse": sparse["bits_per_node_per_step"],
        },
        "bits_per_block_node_per_step": {
            "definition": TAPE_DEFINITIONS["bits_per_block_node_per_step"],
            "dense": dense["bits_per_block_node_per_step"],
            "sparse": sparse["bits_per_block_node_per_step"],
        },
        "exact_reversal_passed": {
            "dense": dense["exact_reversal_passed"],
            "sparse": sparse["exact_reversal_passed"],
        },
    }


def analyze_experiment(record: dict) -> dict:
    """Build a phase-2 analysis document from one measurement record."""
    cases = record.get("cases") or []
    completed = [case for case in cases if case.get("status") == "completed"]
    aborted = [case for case in cases if case.get("status") == "aborted"]
    errors = [case for case in cases if case.get("status") == "error"]
    excluded = []
    for case in cases:
        if case.get("status") == "completed":
            continue
        excluded.append(
            {
                "n_per_block": case.get("n_per_block"),
                "coupling_mode": case.get("coupling_mode"),
                "status": case.get("status"),
                "reason": "Status is not completed, so the case has no timing to compare.",
            }
        )

    grouped: dict[str, list] = defaultdict(list)
    for case in completed:
        grouped[condition_key(case)].append(case)

    efficiency_groups = []
    for key, members in grouped.items():
        node_counts = [member.get("n_per_block") for member in members]
        if len(node_counts) != len(set(node_counts)):
            excluded.append(
                {
                    "coupling_mode": members[0].get("coupling_mode"),
                    "status": "completed",
                    "reason": "Duplicate n_per_block inside one condition group. Ratios were not computed.",
                }
            )
            continue
        if len(set(node_counts)) < 2:
            for member in members:
                same_coupling = [
                    other
                    for other in completed
                    if other is not member and other.get("coupling_mode") == member.get("coupling_mode")
                ]
                others = same_coupling or [other for other in completed if other is not member]
                differing: list[str] = []
                if others:
                    differing = min(
                        (
                            [field for field in CONDITION_FIELDS if member.get(field) != other.get(field)]
                            for other in others
                        ),
                        key=len,
                    )
                reason = (
                    "Not compared because these fields differ: " + ", ".join(differing)
                    if differing
                    else _singleton_reason()
                )
                excluded.append(
                    {
                        "n_per_block": member.get("n_per_block"),
                        "coupling_mode": member.get("coupling_mode"),
                        "status": "completed",
                        "steps": member.get("steps"),
                        "repeats": member.get("repeats"),
                        "warmup_runs": member.get("warmup_runs"),
                        "differing_fields": differing,
                        "reason": reason,
                    }
                )
            continue
        points = sorted((_point(member) for member in members), key=lambda item: item["n_per_block"])
        reference = points[0]
        efficiency_groups.append(
            {
                "condition": json.loads(key),
                "n_ref": reference["n_per_block"],
                "points": points,
                "pairs": [_efficiency_pair(reference, other) for other in points[1:]],
            }
        )

    by_coupling: dict[str, list] = defaultdict(list)
    for case in completed:
        by_coupling[str(case.get("coupling_mode"))].append(_point(case))
    series = {}
    for coupling, points in by_coupling.items():
        ordered = sorted(points, key=lambda item: (item["n_per_block"] or 0))
        keys = {
            (item["steps"], item["repeats"], item["warmup_runs"], item["random_seed"], item["input_dim"])
            for item in ordered
        }
        series[coupling] = {
            "conditions_uniform": len(keys) <= 1,
            "note": (
                "Listing of completed cases. Efficiency ratios are in scaling_efficiency "
                "and use only cases that share the comparison fields."
            ),
            "points": ordered,
        }

    cross: dict[str, list] = defaultdict(list)
    for case in completed:
        cross[condition_key(case, include_coupling=False)].append(case)
    comparisons = []
    unmatched = []
    for members in cross.values():
        by_n: dict[int, dict] = defaultdict(dict)
        for case in members:
            by_n[case.get("n_per_block")][case.get("coupling_mode")] = _point(case)
        for n_per_block, pair in sorted(by_n.items()):
            if "dense" in pair and "sparse" in pair:
                comparisons.append(_dense_sparse_row(pair["dense"], pair["sparse"]))
            else:
                present = sorted(pair)
                unmatched.append(
                    {
                        "n_per_block": n_per_block,
                        "present": present,
                        "reason": (
                            "The other coupling is absent or was measured with different "
                            "steps, repeats, warmup_runs, seed, input_dim, fan_in, or reservoir parameters."
                        ),
                    }
                )

    statistics = []
    for case in completed:
        forward_block = case.get("forward") if isinstance(case.get("forward"), dict) else None
        reverse_block = case.get("reverse") if isinstance(case.get("reverse"), dict) else None
        forward = _summary_of(None if forward_block is None else forward_block.get("execution_time_s"))
        reverse = _summary_of(None if reverse_block is None else reverse_block.get("execution_time_s"))
        statistics.append(
            {
                "n_per_block": case.get("n_per_block"),
                "coupling_mode": case.get("coupling_mode"),
                "forward_time_s": describe_summary(forward) if forward else None,
                "reverse_time_s": describe_summary(reverse) if reverse else None,
            }
        )
    warnings = [
        {
            "code": "no_interval",
            "message": "No confidence interval and no significance test are computed.",
        }
    ]
    seen_warnings = set()
    for entry in statistics:
        for side in (entry["forward_time_s"], entry["reverse_time_s"]):
            if not side:
                continue
            for warning in side["warnings"]:
                key = (warning["code"], entry["coupling_mode"], entry["n_per_block"])
                if key in seen_warnings:
                    continue
                seen_warnings.add(key)
                warnings.append(
                    {
                        "code": warning["code"],
                        "n_per_block": entry["n_per_block"],
                        "coupling_mode": entry["coupling_mode"],
                        "message": warning["message"],
                    }
                )

    def _max_n(coupling: str | None) -> int | None:
        values = [
            case.get("n_per_block")
            for case in completed
            if coupling is None or case.get("coupling_mode") == coupling
        ]
        values = [value for value in values if isinstance(value, int)]
        return max(values) if values else None

    reversal = {
        "completed": len(completed),
        "passed": sum(
            1
            for case in completed
            if isinstance(case.get("exact_reversal"), dict) and case["exact_reversal"].get("passed") is True
        ),
        "failed": sum(
            1
            for case in completed
            if not (isinstance(case.get("exact_reversal"), dict) and case["exact_reversal"].get("passed") is True)
        ),
        "aborted_not_scored": len(aborted),
    }
    configuration = record.get("benchmark_configuration") or {}
    git = (record.get("system") or {}).get("git") or {}
    return {
        "schema_version": 1,
        "kind": "oku_analysis",
        "phase": 2,
        "source_experiment_id": record.get("experiment_id"),
        "source": {
            "experiment_id": record.get("experiment_id"),
            "started_at": record.get("started_at") or record.get("timestamp"),
            "finished_at": record.get("finished_at"),
            "python_version": record.get("python_version"),
            "numpy_version": record.get("numpy_version"),
            "operating_system": record.get("operating_system"),
            "cpu_model": record.get("cpu_model"),
            "compute_backend": record.get("compute_backend"),
            "gpu_model": record.get("gpu_model"),
            "gpu_compute_used": record.get("gpu_compute_used"),
            "git_commit": record.get("git_commit"),
            "git_dirty": record.get("git_dirty"),
            "git_diff_sha256": record.get("git_diff_sha256")
            or (git.get("diff") or {}).get("sha256"),
            "profile_name": configuration.get("profile_name"),
            "profile_sha256": configuration.get("profile_sha256"),
        },
        "counts": {
            "cases": len(cases),
            "completed": len(completed),
            "aborted": len(aborted),
            "error": len(errors),
        },
        "max_completed_n_per_block": {
            "any": _max_n(None),
            "dense": _max_n("dense"),
            "sparse": _max_n("sparse"),
        },
        "performance_scaling": {
            "tape_definitions": TAPE_DEFINITIONS,
            "by_coupling": series,
        },
        "scaling_efficiency": {
            "definition": EFFICIENCY_DEFINITION,
            "groups": efficiency_groups,
            "excluded": excluded,
        },
        "tape_scaling": {
            "definitions": TAPE_DEFINITIONS,
            "note": (
                "bits_per_node_per_step uses both blocks as the denominator. "
                "bits_per_block_node_per_step uses n_per_block. The two are not interchangeable."
            ),
            "groups": [
                {
                    "condition": group["condition"],
                    "points": [
                        {
                            "n_per_block": point["n_per_block"],
                            "tape_bits": point["tape_bits"],
                            "bits_per_node_per_step": point["bits_per_node_per_step"],
                            "bits_per_block_node_per_step": point["bits_per_block_node_per_step"],
                        }
                        for point in group["points"]
                    ],
                }
                for group in efficiency_groups
            ],
        },
        "dense_sparse": {
            "comparisons": comparisons,
            "unmatched": unmatched,
        },
        "memory": {
            "note": "peak_rss_bytes is a sampled measurement. estimated_peak_bytes is the preflight model.",
            "completed": [
                {
                    "n_per_block": point["n_per_block"],
                    "coupling_mode": point["coupling_mode"],
                    "peak_rss_bytes": point["peak_rss_bytes"],
                    "estimated_peak_bytes": point["estimated_peak_bytes"],
                }
                for points in series.values()
                for point in points["points"]
            ],
        },
        "exact_reversal": reversal,
        "statistics": statistics,
        "warnings": warnings,
        "comparability_notes": [
            "Efficiency ratios use only completed cases that share every comparison field.",
            "A listing by node count is not itself a controlled scaling curve when steps or repeats differ.",
            "Estimated peak memory is not a measurement of RSS.",
            "No CPU-versus-GPU performance comparison is present. gpu_compute_used is recorded and no GPU timing is analyzed.",
            "No confidence interval and no significance test are computed.",
        ],
    }

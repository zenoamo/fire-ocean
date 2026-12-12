"""Reservoir benchmark for ``fire_ocean.reservoir.ReversibleChaosReservoir``.

The reservoir class is called as it ships. This module times that call,
records the entropy tape it produces, and checks bit-for-bit reversal.
It does not change leak, gain, coupling math, or the evaluation freeze.

Value kinds
-----------
measured
    Clock, RSS sample, tape length, or a state comparison from this run.
estimated
    The capacity model used to decide whether a case may start.
derived
    Arithmetic from measured values and the recorded configuration.
"""

from __future__ import annotations

import copy
import gc
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fire_ocean.reservoir import ReversibleChaosReservoir

from oku_lab.core.experiment import build_envelope, export_csv, export_json, utc_now_iso
from oku_lab.core.metrics import milliseconds_per_step, steps_per_second, summarize
from oku_lab.core.runner import RssMonitor, decide_memory
from oku_lab.core.system_info import collect_system_info, repo_root, sha256_file


MEMORY_MODEL = "oku_reservoir_peak_v1"
DENSE_QR_MATRICES = 7
FRAGMENTATION_HEADROOM_BYTES = 256 * 1024 * 1024

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "benchmark_profiles.json"

MEMORY_MODEL_NOTES = (
    "Preflight capacity model, not a trace of resident memory. "
    f"Dense term: {DENSE_QR_MATRICES} float64 n×n matrices. The constructor "
    "builds two orthogonal matrices one after the other. During the second "
    "factorization the first matrix is still retained, and the factorization "
    "holds the input, a transposed workspace, Q, and R, followed by a scaled "
    "copy of Q. The count 7 is a structural upper bound for that moment. "
    "Sparse term: partner indices and weights for both blocks. "
    "Tape term: 2*n bits per step, the cost of recording a flag on every node, "
    "which is an upper bound and not a forecast of the measured tape. "
    "Feature term: the per-step feature list plus the stacked array returned "
    "by run(). Headroom: a fixed allocation for allocator fragmentation. "
    "A case starts only when estimated_peak_bytes <= floor(available_bytes * safety_fraction)."
)

PROTOCOL = {
    "clock": "time.perf_counter",
    "algorithm": "fire_ocean.reservoir.ReversibleChaosReservoir, called unchanged",
    "compute_backend": "numpy",
    "initialization": "The constructor, timed once per case.",
    "inputs": (
        "numpy.random.Generator.normal, float64, shape (steps, input_dim). "
        "The Generator seed equals the reservoir seed."
    ),
    "warmup": (
        "Each warmup iteration calls run(inputs), then reverse_run(inputs), then reset(). "
        "Warmup timings are excluded from the published summaries."
    ),
    "forward": "reservoir.run(inputs), and nothing else inside the timed region.",
    "reverse": "reservoir.reverse_run(inputs), and nothing else inside the timed region.",
    "feature_arrays": (
        "The arrays returned by run and reverse_run are deleted before the other "
        "direction is timed, matching the caller pattern in examples/benchmark_scale.py. "
        "Deletion sits outside both timed regions."
    ),
    "repeats_share_seed": "Every repeat uses the same weights and the same input draws.",
    "statistics": (
        "mean, median, sample standard deviation with divisor n-1, minimum, maximum. "
        "stdev is null when fewer than two values were summarized."
    ),
    "summaries": "Published only when every requested repeat finishes without an exception.",
    "exact_reversal": (
        "passed is true only when every requested repeat restores a, b, the tape bytes, "
        "the tape bit count, and the step count bit for bit."
    ),
}

LEGEND = {
    "measured": "Clock, RSS sample, tape length, or state comparison from this run.",
    "estimated": "Capacity model used before the run. Not a measurement of the reservoir.",
    "derived": "Arithmetic from measured values and the recorded configuration.",
}


@dataclass(frozen=True)
class CaseSpec:
    n_per_block: int
    coupling: str
    steps: int
    repeats: int
    warmup_runs: int
    seed: int
    input_dim: int
    fan_in: int
    safety_fraction: float
    rss_sample_interval_s: float
    reservoir: dict


@dataclass
class Measured:
    init_s: float | None
    warmup_exact: list[bool]
    repeats: list[dict]
    failure: dict | None
    failure_stage: str | None
    memory_abort: bool


def _as_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _as_fraction(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"{name} must be in (0, 1]")
    return number


def _as_positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not number > 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def validate_profile(profile: dict) -> None:
    if not isinstance(profile, dict):
        raise ValueError("profile must be an object")
    if profile.get("benchmark") != "reservoir":
        raise ValueError("phase 1 loader accepts benchmark 'reservoir' only")
    _as_int("seed", profile.get("seed"), minimum=0)
    _as_int("input_dim", profile.get("input_dim"), minimum=1)
    _as_int("fan_in", profile.get("fan_in"), minimum=1)
    _as_int("warmup_runs", profile.get("warmup_runs"), minimum=0)
    _as_int("repeats", profile.get("repeats"), minimum=1)
    _as_int("steps", profile.get("steps"), minimum=1)
    _as_fraction("safety_fraction", profile.get("safety_fraction"))
    _as_positive_float("rss_sample_interval_s", profile.get("rss_sample_interval_s"))
    reservoir = profile.get("reservoir")
    if not isinstance(reservoir, dict):
        raise ValueError("reservoir parameters must be an object")
    for key in (
        "leak_exponents",
        "contract_periods",
        "event_threshold",
        "gain",
        "rho",
        "input_scale",
        "scale",
    ):
        if key not in reservoir:
            raise ValueError(f"reservoir.{key} is required")
    leaks = reservoir["leak_exponents"]
    periods = reservoir["contract_periods"]
    if not isinstance(leaks, list) or not leaks:
        raise ValueError("leak_exponents must be a non-empty list")
    if not isinstance(periods, list) or not periods:
        raise ValueError("contract_periods must be a non-empty list")
    for item in leaks:
        _as_int("leak_exponents item", item, minimum=0)
    for item in periods:
        _as_int("contract_periods item", item, minimum=0)
    if reservoir["event_threshold"] is not None:
        _as_positive_float("event_threshold", reservoir["event_threshold"])
    for key in ("gain", "rho", "input_scale"):
        if isinstance(reservoir[key], bool) or not isinstance(reservoir[key], (int, float)):
            raise ValueError(f"reservoir.{key} must be a number")
    _as_int("scale", reservoir["scale"], minimum=1)
    cases = profile.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{index}] must be an object")
        _as_int(f"cases[{index}].n_per_block", case.get("n_per_block"), minimum=1)
        if case.get("coupling") not in ("dense", "sparse"):
            raise ValueError(f"cases[{index}].coupling must be 'dense' or 'sparse'")
        for key, minimum in (("steps", 1), ("repeats", 1), ("warmup_runs", 0)):
            if key in case:
                _as_int(f"cases[{index}].{key}", case[key], minimum=minimum)


def load_profile(name: str, path: Path | None = None) -> dict:
    profile_path = DEFAULT_PROFILE_PATH if path is None else Path(path)
    document = json.loads(profile_path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("benchmark profile schema_version must be 1")
    profiles = document.get("profiles")
    if not isinstance(profiles, dict) or name not in profiles:
        known = ", ".join(sorted(profiles)) if isinstance(profiles, dict) else ""
        raise KeyError(f"unknown profile {name!r}; known: {known}")
    profile = profiles[name]
    validate_profile(profile)
    return profile


def resolve_case(profile: dict, case: dict) -> CaseSpec:
    reservoir = copy.deepcopy(profile["reservoir"])
    return CaseSpec(
        n_per_block=_as_int("n_per_block", case["n_per_block"], minimum=1),
        coupling=case["coupling"],
        steps=_as_int("steps", case.get("steps", profile["steps"]), minimum=1),
        repeats=_as_int("repeats", case.get("repeats", profile["repeats"]), minimum=1),
        warmup_runs=_as_int(
            "warmup_runs", case.get("warmup_runs", profile["warmup_runs"]), minimum=0
        ),
        seed=_as_int("seed", profile["seed"], minimum=0),
        input_dim=_as_int("input_dim", profile["input_dim"], minimum=1),
        fan_in=_as_int("fan_in", profile["fan_in"], minimum=1),
        safety_fraction=_as_fraction("safety_fraction", profile["safety_fraction"]),
        rss_sample_interval_s=_as_positive_float(
            "rss_sample_interval_s", profile["rss_sample_interval_s"]
        ),
        reservoir=reservoir,
    )


def estimate_reservoir_peak_bytes(
    *,
    n_per_block: int,
    coupling: str,
    input_dim: int,
    fan_in: int,
    steps: int,
) -> dict:
    """Return the preflight capacity model for one case.

    The returned peak is estimated. It is the input to the abort rule and
    is not reported as memory usage.
    """
    if coupling not in ("dense", "sparse"):
        raise ValueError("coupling must be 'dense' or 'sparse'")
    n = _as_int("n_per_block", n_per_block, minimum=1)
    components: dict[str, int] = {}
    if coupling == "dense":
        components["dense_qr_matrices"] = DENSE_QR_MATRICES * n * n * 8
        components["step_temporaries"] = 8 * n * 8
    else:
        components["sparse_partners"] = 2 * n * fan_in * 8
        components["sparse_weights"] = 2 * n * fan_in * 8
        components["step_temporaries"] = 4 * n * fan_in * 8
    components["input_weights"] = 2 * n * input_dim * 8
    components["state"] = 2 * n * 8
    components["metadata_vectors"] = 6 * n * 8
    components["inputs"] = steps * input_dim * 8
    # run() keeps a Python list of feature rows and then a stacked copy.
    components["feature_matrix"] = 2 * steps * (2 * n) * 8
    components["tape_worst_case"] = (2 * n * steps + 7) // 8
    components["fragmentation_headroom"] = FRAGMENTATION_HEADROOM_BYTES
    return {
        "model": MEMORY_MODEL,
        "kind": "estimated",
        "estimated_peak_bytes": int(sum(components.values())),
        "components_bytes": components,
        "tape_term": "worst-case 2*n bits per step, not a predicted tape rate",
    }


def reversal_verdict(flags: list[bool], requested_repeats: int) -> dict:
    """Score reversal. ``passed`` requires every requested repeat to match."""
    successes = sum(1 for flag in flags if flag)
    finished = len(flags)
    passed = (
        requested_repeats > 0
        and finished == requested_repeats
        and successes == requested_repeats
    )
    rate = (successes / requested_repeats) if requested_repeats else None
    return {
        "kind": "measured",
        "passed": passed,
        "successes": successes,
        "requested_repeats": requested_repeats,
        "finished_repeats": finished,
        "success_rate": rate,
        "per_repeat": [bool(flag) for flag in flags],
        "definition": (
            "passed is true only when every requested repeat restores blocks a and b, "
            "the entropy-tape bytes, the tape bit count, and the step count bit for bit "
            "to the state taken immediately before reservoir.run. success_rate uses the "
            "requested repeat count as the denominator, so an unfinished repeat is not a success."
        ),
    }


def _states_equal(before, after) -> bool:
    a0, b0, tape0 = before
    a1, b1, tape1 = after
    return bool(
        np.array_equal(a0, a1)
        and np.array_equal(b0, b1)
        and bytes(tape0[0]) == bytes(tape1[0])
        and int(tape0[1]) == int(tape1[1])
        and int(tape0[2]) == int(tape1[2])
    )


def _exception_record(exc: BaseException, *, stage: str, repeat_index: int | None = None) -> dict:
    record = {
        "type": type(exc).__name__,
        "message": str(exc),
        "stage": stage,
        "traceback": traceback.format_exc(),
    }
    if repeat_index is not None:
        record["repeat_index"] = repeat_index
    return record


def _series(values: list, *, kind: str, derivation: str | None = None) -> dict:
    body = {
        "summary": summarize(values, kind=kind).as_dict(),
        "values": list(values),
    }
    if derivation is not None:
        body["derivation"] = derivation
    return body


def _timing_block(elapsed: list[float], steps: int) -> dict:
    milliseconds = [milliseconds_per_step(value, steps) for value in elapsed]
    rates = [steps_per_second(value, steps) for value in elapsed]
    defined = [rate for rate in rates if rate is not None]
    if len(defined) == len(rates):
        throughput: dict = _series(defined, kind="derived", derivation="steps / elapsed_s")
    else:
        throughput = {
            "summary": None,
            "values": rates,
            "kind": "derived",
            "derivation": "steps / elapsed_s",
            "note": (
                "steps_per_second is null when elapsed time is 0. "
                "A summary is omitted unless every repeat has a defined rate."
            ),
        }
    return {
        "execution_time_s": _series(elapsed, kind="measured"),
        "milliseconds_per_step": _series(
            milliseconds, kind="derived", derivation="elapsed_s * 1000 / steps"
        ),
        "steps_per_second": throughput,
    }


def _tape_block(repeats: list[dict], spec: CaseSpec) -> dict:
    bits = [int(item["tape_bits"]) for item in repeats]
    stored = [int(item["tape_bytes"]) for item in repeats]
    total_nodes = 2 * spec.n_per_block
    return {
        "total_bits": _series(bits, kind="measured"),
        "stored_bytes": _series(stored, kind="measured"),
        "bits_per_step": _series(
            [b / spec.steps for b in bits],
            kind="derived",
            derivation="tape_bits / steps",
        ),
        "bits_per_node_per_step": _series(
            [b / (total_nodes * spec.steps) for b in bits],
            kind="derived",
            derivation="tape_bits / (total_reservoir_nodes * steps)",
        ),
        "bits_per_block_node_per_step": _series(
            [b / (spec.n_per_block * spec.steps) for b in bits],
            kind="derived",
            derivation="tape_bits / (n_per_block * steps)",
        ),
        "stored_bytes_note": (
            "Packed bitstream length reported by tape_bytes. "
            "This is the raw stored size, not a compressed size."
        ),
        "definitions": {
            "total_reservoir_nodes": "2 * n_per_block",
            "bits_per_node_per_step": "Denominator is total_reservoir_nodes.",
            "bits_per_block_node_per_step": (
                "Denominator is n_per_block. The Fire Ocean scale table uses this "
                "node count when it quotes bits per node."
            ),
        },
    }


def _blank_measurements(case: dict) -> None:
    case["initialization_time_s"] = None
    case["warmup"] = None
    case["forward"] = None
    case["reverse"] = None
    case["entropy_tape"] = None
    case["peak_memory"] = None
    case["exact_reversal"] = None
    case["raw_result"] = None


def _case_shell(spec: CaseSpec, estimate: dict, decision) -> dict:
    total = 2 * spec.n_per_block
    return {
        "benchmark_name": "reservoir",
        "n_per_block": spec.n_per_block,
        "total_reservoir_nodes": total,
        "node_count": total,
        "coupling_mode": spec.coupling,
        "steps": spec.steps,
        "repeats": spec.repeats,
        "warmup_runs": spec.warmup_runs,
        "random_seed": spec.seed,
        "input_dim": spec.input_dim,
        "fan_in": spec.fan_in,
        "compute_backend": "numpy",
        "gpu_compute_used": False,
        "reservoir_parameters": copy.deepcopy(spec.reservoir),
        "memory_estimate": {
            "model": estimate,
            "decision": decision.as_dict(),
        },
        "status": None,
        "started": False,
        "abort_stage": None,
        "abort_reason": None,
        "error": None,
    }


def _measure(spec: CaseSpec, monitor: RssMonitor) -> Measured:
    try:
        params = spec.reservoir
        started = time.perf_counter()
        reservoir = ReversibleChaosReservoir(
            n_per_block=spec.n_per_block,
            input_dim=spec.input_dim,
            leak_exponents=tuple(int(item) for item in params["leak_exponents"]),
            contract_periods=tuple(int(item) for item in params["contract_periods"]),
            event_threshold=params["event_threshold"],
            gain=float(params["gain"]),
            rho=float(params["rho"]),
            input_scale=float(params["input_scale"]),
            scale=int(params["scale"]),
            seed=spec.seed,
            coupling=spec.coupling,
            fan_in=spec.fan_in,
        )
        init_s = time.perf_counter() - started
    except MemoryError as exc:
        return Measured(None, [], [], _exception_record(exc, stage="initialization"), "initialization", True)
    except Exception as exc:
        return Measured(None, [], [], _exception_record(exc, stage="initialization"), "initialization", False)

    monitor.checkpoint()
    inputs = np.random.default_rng(spec.seed).normal(size=(spec.steps, spec.input_dim))
    initial = reservoir.get_state()
    warmup_exact: list[bool] = []
    try:
        for _ in range(spec.warmup_runs):
            reservoir.run(inputs)
            reservoir.reverse_run(inputs)
            warmup_exact.append(_states_equal(initial, reservoir.get_state()))
            reservoir.reset()
    except MemoryError as exc:
        return Measured(
            init_s, warmup_exact, [], _exception_record(exc, stage="warmup"), "warmup", True
        )
    except Exception as exc:
        return Measured(
            init_s, warmup_exact, [], _exception_record(exc, stage="warmup"), "warmup", False
        )

    repeats: list[dict] = []
    for index in range(spec.repeats):
        try:
            reservoir.reset()
            before = reservoir.get_state()
            started = time.perf_counter()
            features = reservoir.run(inputs)
            forward_s = time.perf_counter() - started
            del features
            monitor.checkpoint()
            tape_bits = int(reservoir.tape_bits)
            tape_bytes = int(reservoir.tape_bytes)
            started = time.perf_counter()
            reversed_features = reservoir.reverse_run(inputs)
            reverse_s = time.perf_counter() - started
            del reversed_features
            exact = _states_equal(before, reservoir.get_state())
            monitor.checkpoint()
        except MemoryError as exc:
            return Measured(
                init_s,
                warmup_exact,
                repeats,
                _exception_record(exc, stage="repeat", repeat_index=index),
                "repeat",
                True,
            )
        except Exception as exc:
            return Measured(
                init_s,
                warmup_exact,
                repeats,
                _exception_record(exc, stage="repeat", repeat_index=index),
                "repeat",
                False,
            )
        repeats.append(
            {
                "index": index,
                "forward_s": forward_s,
                "reverse_s": reverse_s,
                "tape_bits": tape_bits,
                "tape_bytes": tape_bytes,
                "exact": bool(exact),
            }
        )
    del reservoir
    return Measured(init_s, warmup_exact, repeats, None, None, False)


def _attach_init(case: dict, init_s: float | None) -> None:
    if init_s is None:
        case["initialization_time_s"] = None
        return
    case["initialization_time_s"] = _series([init_s], kind="measured")


def _assemble(spec: CaseSpec, estimate: dict, decision, monitor: RssMonitor, measured: Measured) -> dict:
    case = _case_shell(spec, estimate, decision)
    case["started"] = True
    case["peak_memory"] = monitor.as_dict()
    _attach_init(case, measured.init_s)
    case["warmup"] = {
        "runs": spec.warmup_runs,
        "excluded_from_summaries": True,
        "exact_reversal_per_run": [bool(flag) for flag in measured.warmup_exact],
        "note": "Warmup calls run, reverse_run, and reset. Those timings are not summarized.",
    }
    flags = [bool(item["exact"]) for item in measured.repeats]
    case["exact_reversal"] = reversal_verdict(flags, spec.repeats)
    case["raw_result"] = {
        "repeats": measured.repeats,
        "failure_stage": measured.failure_stage,
    }
    if measured.memory_abort:
        case["status"] = "aborted"
        case["abort_stage"] = "runtime"
        message = (measured.failure or {}).get("message", "")
        case["abort_reason"] = (
            f"MemoryError during {measured.failure_stage}: {message}. "
            "The case was stopped. Summaries are omitted because the requested "
            "repeat series did not finish. Finished repeats, if any, are in raw_result."
        )
        case["error"] = measured.failure
        case["forward"] = None
        case["reverse"] = None
        case["entropy_tape"] = None
        return case
    if measured.failure is not None:
        case["status"] = "error"
        case["error"] = measured.failure
        case["forward"] = None
        case["reverse"] = None
        case["entropy_tape"] = None
        return case
    case["status"] = "completed"
    case["forward"] = _timing_block([item["forward_s"] for item in measured.repeats], spec.steps)
    case["reverse"] = _timing_block([item["reverse_s"] for item in measured.repeats], spec.steps)
    case["entropy_tape"] = _tape_block(measured.repeats, spec)
    case["raw_result"] = {"repeats": measured.repeats}
    return case


def _format_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def _log_outcome(case: dict, log) -> None:
    coupling = case["coupling_mode"]
    n = case["n_per_block"]
    status = case["status"]
    if status == "aborted":
        log(f"aborted {coupling} n_per_block={n} stage={case['abort_stage']} {case['abort_reason']}")
        return
    if status != "completed":
        error = case.get("error") or {}
        log(
            f"error {coupling} n_per_block={n} "
            f"stage={error.get('stage')} {error.get('type')}: {error.get('message')}"
        )
        return
    forward_ms = case["forward"]["milliseconds_per_step"]["summary"]["median"]
    reverse_rate = case["reverse"]["steps_per_second"]["summary"]
    reverse_text = "null" if reverse_rate is None else f"{reverse_rate['median']:.4f}"
    exact = case["exact_reversal"]["passed"]
    log(
        f"completed {coupling} n_per_block={n} "
        f"forward_ms_per_step_median={forward_ms:.4f} "
        f"reverse_steps_per_s_median={reverse_text} "
        f"exact_reversal={str(exact).lower()}"
    )


def execute_case(spec: CaseSpec, *, log=print) -> dict:
    estimate = estimate_reservoir_peak_bytes(
        n_per_block=spec.n_per_block,
        coupling=spec.coupling,
        input_dim=spec.input_dim,
        fan_in=spec.fan_in,
        steps=spec.steps,
    )
    decision = decide_memory(
        estimate["estimated_peak_bytes"],
        safety_fraction=spec.safety_fraction,
    )
    if not decision.allowed:
        case = _case_shell(spec, estimate, decision)
        case["status"] = "aborted"
        case["started"] = False
        case["abort_stage"] = "preflight"
        case["abort_reason"] = decision.reason
        _blank_measurements(case)
        _log_outcome(case, log)
        return case

    log(
        f"start {spec.coupling} n_per_block={spec.n_per_block} "
        f"steps={spec.steps} repeats={spec.repeats} "
        f"estimated_peak={_format_bytes(estimate['estimated_peak_bytes'])}"
    )
    gc.collect()
    monitor = RssMonitor(spec.rss_sample_interval_s)
    try:
        with monitor:
            measured = _measure(spec, monitor)
    except MemoryError as exc:
        case = _case_shell(spec, estimate, decision)
        case["started"] = True
        case["status"] = "aborted"
        case["abort_stage"] = "runtime"
        case["abort_reason"] = (
            f"MemoryError escaped the case runner: {exc}. "
            "Summaries were not produced."
        )
        case["error"] = _exception_record(exc, stage="runner")
        _blank_measurements(case)
        case["peak_memory"] = monitor.as_dict()
        _log_outcome(case, log)
        return case
    case = _assemble(spec, estimate, decision, monitor, measured)
    _log_outcome(case, log)
    return case


def _select_profile(
    profile: dict,
    *,
    coupling: str | None,
    max_nodes: int | None,
    safety_fraction: float | None,
) -> dict:
    if coupling is not None and coupling not in ("dense", "sparse"):
        raise ValueError("coupling must be 'dense' or 'sparse'")
    if max_nodes is not None:
        _as_int("max_nodes", max_nodes, minimum=1)
    effective = copy.deepcopy(profile)
    if safety_fraction is not None:
        effective["safety_fraction"] = _as_fraction("safety_fraction", safety_fraction)
    selected = []
    for case in effective["cases"]:
        if coupling is not None and case["coupling"] != coupling:
            continue
        if max_nodes is not None and case["n_per_block"] > max_nodes:
            continue
        selected.append(case)
    if not selected:
        raise ValueError("no cases left after selection")
    effective["cases"] = selected
    validate_profile(effective)
    return effective


def _default_log(message: str) -> None:
    print(message, flush=True)


def run_profile(
    profile_name: str = "reservoir_scale",
    *,
    profile_path: Path | None = None,
    output_dir: Path | None = None,
    coupling: str | None = None,
    max_nodes: int | None = None,
    safety_fraction: float | None = None,
    write: bool = True,
    log=None,
) -> dict:
    """Run one reservoir profile and, by default, write JSON and CSV."""
    if log is None:
        log = _default_log
    path = DEFAULT_PROFILE_PATH if profile_path is None else Path(profile_path)
    loaded = load_profile(profile_name, path)
    effective = _select_profile(
        loaded,
        coupling=coupling,
        max_nodes=max_nodes,
        safety_fraction=safety_fraction,
    )
    root = repo_root()
    system = collect_system_info(root)
    source = root / "fire_ocean" / "reservoir.py"
    measured_sources = {
        "fire_ocean/reservoir.py": {
            "sha256": sha256_file(source),
            "role": "algorithm under measurement",
        }
    }
    configuration = {
        "profile_name": profile_name,
        "profile_path": str(path.resolve()),
        "profile_sha256": sha256_file(path),
        "selection": {
            "coupling": coupling,
            "max_nodes": max_nodes,
            "safety_fraction_override": safety_fraction,
        },
        "profile": effective,
    }
    result = build_envelope(
        benchmark_name="reservoir",
        configuration=configuration,
        system=system,
        measured_sources=measured_sources,
    )
    result["legend"] = LEGEND
    result["protocol"] = PROTOCOL
    result["memory_model"] = {
        "name": MEMORY_MODEL,
        "dense_qr_matrices": DENSE_QR_MATRICES,
        "fragmentation_headroom_bytes": FRAGMENTATION_HEADROOM_BYTES,
        "safety_fraction": effective["safety_fraction"],
        "notes": MEMORY_MODEL_NOTES,
    }
    result["gpu_benchmark"] = {
        "status": "not_run",
        "reason": (
            "Phase 1 executes the reservoir with NumPy on the CPU. "
            "GPU identity is recorded when detection succeeds. No GPU timing is collected."
        ),
    }
    result["comparability"] = {
        "cpu_versus_gpu": (
            "This record contains no CPU-versus-GPU comparison. "
            "That comparison would require the same computation, the same precision, "
            "and the same measurement conditions on both sides."
        )
    }
    log(
        f"experiment {result['experiment_id']} backend=numpy "
        f"gpu_compute_used=false profile={profile_name} cases={len(effective['cases'])}"
    )
    cases = []
    for case in effective["cases"]:
        spec = resolve_case(effective, case)
        try:
            cases.append(execute_case(spec, log=log))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            estimate = estimate_reservoir_peak_bytes(
                n_per_block=spec.n_per_block,
                coupling=spec.coupling,
                input_dim=spec.input_dim,
                fan_in=spec.fan_in,
                steps=spec.steps,
            )
            shell = _case_shell(
                spec,
                estimate,
                decide_memory(
                    estimate["estimated_peak_bytes"],
                    safety_fraction=spec.safety_fraction,
                ),
            )
            shell["status"] = "error"
            shell["error"] = _exception_record(exc, stage="runner")
            _blank_measurements(shell)
            _log_outcome(shell, log)
            cases.append(shell)
    result["cases"] = cases
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["status"]] = counts.get(case["status"], 0) + 1
    result["case_status_counts"] = counts
    result["status"] = "finished"
    result["finished_at"] = utc_now_iso()
    result["reproducibility"]["finished_at"] = result["finished_at"]
    if write:
        directory = (
            Path(__file__).resolve().parents[1] / "reports"
            if output_dir is None
            else Path(output_dir)
        )
        json_path = directory / f"{result['experiment_id']}.json"
        csv_path = directory / f"{result['experiment_id']}.csv"
        result["report_files"] = {
            "json": str(json_path.resolve()),
            "csv": str(csv_path.resolve()),
        }
        export_json(result, json_path)
        export_csv(result, csv_path)
        log(f"report json {json_path.resolve()}")
        log(f"report csv {csv_path.resolve()}")
    else:
        result["report_files"] = None
    return result

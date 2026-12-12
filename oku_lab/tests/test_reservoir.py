"""Reservoir benchmark: profile contract, preflight abort, and a real smoke run."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from oku_lab.benchmarks.reservoir import (
    DENSE_QR_MATRICES,
    FRAGMENTATION_HEADROOM_BYTES,
    estimate_reservoir_peak_bytes,
    load_profile,
    resolve_case,
    reversal_verdict,
    run_profile,
)
from oku_lab.core.system_info import read_project_version

SPEC_NODES = [64, 256, 1024, 4096, 16384, 32768, 65536, 131072]
GIB = 1024**3


def test_scale_profile_lists_every_specified_size_in_both_couplings():
    profile = load_profile("reservoir_scale")
    assert profile["input_dim"] == 32
    assert profile["seed"] == 0
    assert profile["fan_in"] == 8
    assert profile["safety_fraction"] == 0.5
    reservoir = profile["reservoir"]
    assert reservoir["leak_exponents"] == [1, 2, 3]
    assert reservoir["contract_periods"] == [1, 2]
    assert reservoir["event_threshold"] is None
    assert reservoir["gain"] == 0.8
    assert reservoir["rho"] == 1.5
    assert reservoir["input_scale"] == 1.0
    assert reservoir["scale"] == 4096
    for coupling in ("dense", "sparse"):
        got = sorted(
            case["n_per_block"] for case in profile["cases"] if case["coupling"] == coupling
        )
        assert got == SPEC_NODES
    first = resolve_case(profile, profile["cases"][0])
    assert first.n_per_block == 64
    assert first.coupling == "dense"
    assert first.steps == 100
    assert first.repeats == 5
    assert first.input_dim == 32


def test_smoke_case_inherits_profile_step_count():
    profile = load_profile("reservoir_smoke")
    assert "steps" not in profile["cases"][0]
    spec = resolve_case(profile, profile["cases"][0])
    assert spec.steps == profile["steps"] == 16
    assert spec.repeats == 2
    assert spec.warmup_runs == 1


def test_unknown_profile_names_the_known_ones():
    with pytest.raises(KeyError, match="unknown profile"):
        load_profile("missing")


def test_capacity_model_is_explicit():
    sparse = estimate_reservoir_peak_bytes(
        n_per_block=128, coupling="sparse", input_dim=32, fan_in=8, steps=10
    )
    components = sparse["components_bytes"]
    assert components["sparse_partners"] == 2 * 128 * 8 * 8
    assert components["sparse_weights"] == 2 * 128 * 8 * 8
    assert components["tape_worst_case"] == (2 * 128 * 10 + 7) // 8
    assert components["feature_matrix"] == 2 * 10 * (2 * 128) * 8
    assert components["fragmentation_headroom"] == FRAGMENTATION_HEADROOM_BYTES
    assert "dense_qr_matrices" not in components
    assert sparse["kind"] == "estimated"
    assert sparse["estimated_peak_bytes"] == sum(components.values())
    assert "not a predicted tape rate" in sparse["tape_term"]

    dense_256 = estimate_reservoir_peak_bytes(
        n_per_block=256, coupling="dense", input_dim=32, fan_in=8, steps=10
    )
    dense_512 = estimate_reservoir_peak_bytes(
        n_per_block=512, coupling="dense", input_dim=32, fan_in=8, steps=10
    )
    assert dense_256["components_bytes"]["dense_qr_matrices"] == DENSE_QR_MATRICES * 256 * 256 * 8
    assert (
        dense_512["components_bytes"]["dense_qr_matrices"]
        == 4 * dense_256["components_bytes"]["dense_qr_matrices"]
    )
    assert "sparse_partners" not in dense_256["components_bytes"]

    huge_dense = estimate_reservoir_peak_bytes(
        n_per_block=32768, coupling="dense", input_dim=32, fan_in=8, steps=5
    )
    assert huge_dense["estimated_peak_bytes"] > 32 * GIB
    largest_sparse = estimate_reservoir_peak_bytes(
        n_per_block=131072, coupling="sparse", input_dim=32, fan_in=8, steps=10
    )
    assert largest_sparse["estimated_peak_bytes"] < 2 * GIB


def test_reversal_passes_only_when_every_requested_repeat_matches():
    assert reversal_verdict([True, True], 2)["passed"] is True
    mismatch = reversal_verdict([True, False], 2)
    assert mismatch["passed"] is False
    assert mismatch["success_rate"] == 0.5
    unfinished = reversal_verdict([True], 2)
    assert unfinished["passed"] is False
    assert unfinished["success_rate"] == 0.5
    assert reversal_verdict([], 2)["passed"] is False
    assert reversal_verdict([True], 1)["passed"] is True


def test_preflight_abort_does_not_construct(monkeypatch, tmp_path: Path):
    calls = []

    def forbid(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("constructor should not run")

    monkeypatch.setattr(
        "oku_lab.benchmarks.reservoir.ReversibleChaosReservoir",
        forbid,
    )
    result = run_profile(
        "reservoir_smoke",
        output_dir=tmp_path,
        safety_fraction=1e-12,
        write=True,
        log=lambda _message: None,
    )
    assert calls == []
    assert result["gpu_compute_used"] is False
    assert result["compute_backend"] == "numpy"
    assert result["gpu_benchmark"]["status"] == "not_run"
    assert result["case_status_counts"] == {"aborted": 2}
    assert result["benchmark_configuration"]["selection"]["safety_fraction_override"] == 1e-12
    for case in result["cases"]:
        assert case["status"] == "aborted"
        assert case["abort_stage"] == "preflight"
        assert case["started"] is False
        assert case["forward"] is None
        assert case["reverse"] is None
        assert case["initialization_time_s"] is None
        assert case["entropy_tape"] is None
        assert case["exact_reversal"] is None
        assert case["peak_memory"] is None
        assert case["gpu_compute_used"] is False
        assert "not a measurement" in case["abort_reason"]
        assert "not started" in case["abort_reason"]
    with Path(result["report_files"]["csv"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["status"] == "aborted"
    assert rows[0]["forward_time_median_s"] == ""
    assert "not a measurement" in rows[0]["abort_reason"]


def test_empty_selection_is_rejected_before_a_run():
    with pytest.raises(ValueError, match="no cases"):
        run_profile("reservoir_smoke", max_nodes=1, write=False, log=lambda _message: None)


def test_smoke_profile_measures_reversal_and_exports(tmp_path: Path):
    result = run_profile(
        "reservoir_smoke",
        output_dir=tmp_path,
        write=True,
        log=lambda _message: None,
    )
    assert result["status"] == "finished"
    assert result["benchmark_name"] == "reservoir"
    assert result["phase"] == 1
    assert result["gpu_compute_used"] is False
    assert result["compute_backend"] == "numpy"
    assert result["gpu_benchmark"]["status"] == "not_run"
    assert result["case_status_counts"] == {"completed": 2}
    assert result["protocol"]["clock"] == "time.perf_counter"
    assert result["legend"]["estimated"]
    assert "CPU-versus-GPU" in result["comparability"]["cpu_versus_gpu"]
    root = Path(__file__).resolve().parents[2]
    source = root / "fire_ocean" / "reservoir.py"
    recorded = result["measured_sources"]["fire_ocean/reservoir.py"]["sha256"]
    assert recorded == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["repository_version"] == read_project_version(root / "pyproject.toml")
    assert re_commit(result["git_commit"])
    assert isinstance(result["cpu_model"], str) and result["cpu_model"]
    assert result["system"]["ram_total_bytes"] > 0
    assert result["system"]["gpu"]["compute_used"] is False
    if result["system"]["gpu"]["detected"]:
        assert result["gpu_model"]
    else:
        assert result["gpu_model"] is None

    by_coupling = {case["coupling_mode"]: case for case in result["cases"]}
    assert set(by_coupling) == {"dense", "sparse"}
    assert by_coupling["dense"]["n_per_block"] == 32
    assert by_coupling["sparse"]["n_per_block"] == 64
    for case in result["cases"]:
        assert case["status"] == "completed"
        assert case["node_count"] == 2 * case["n_per_block"]
        assert case["compute_backend"] == "numpy"
        assert case["gpu_compute_used"] is False
        assert case["exact_reversal"]["passed"] is True
        assert case["exact_reversal"]["kind"] == "measured"
        assert case["exact_reversal"]["success_rate"] == 1.0
        init = case["initialization_time_s"]["summary"]
        assert init["kind"] == "measured"
        assert init["count"] == 1
        assert init["stdev"] is None
        assert init["median"] > 0
        forward = case["forward"]
        assert forward["execution_time_s"]["summary"]["kind"] == "measured"
        assert forward["execution_time_s"]["summary"]["count"] == 2
        assert isinstance(forward["execution_time_s"]["summary"]["stdev"], float)
        assert forward["execution_time_s"]["summary"]["median"] > 0
        assert forward["milliseconds_per_step"]["summary"]["kind"] == "derived"
        assert forward["steps_per_second"]["summary"]["median"] > 0
        assert case["reverse"]["execution_time_s"]["summary"]["median"] > 0
        tape = case["entropy_tape"]["total_bits"]
        assert tape["summary"]["kind"] == "measured"
        assert tape["summary"]["median"] >= 0
        assert case["entropy_tape"]["bits_per_node_per_step"]["summary"]["kind"] == "derived"
        assert "total_reservoir_nodes" in case["entropy_tape"]["bits_per_node_per_step"]["derivation"]
        peak = case["peak_memory"]
        assert peak["kind"] == "measured"
        assert peak["peak_rss_bytes"] >= peak["baseline_rss_bytes"]
        assert "lower bound" in peak["limitation"]
        estimate = case["memory_estimate"]
        assert estimate["model"]["kind"] == "estimated"
        assert estimate["decision"]["allowed"] is True
        assert (
            estimate["model"]["estimated_peak_bytes"]
            == estimate["decision"]["estimated_peak_bytes"]["value"]
        )
        assert len(case["raw_result"]["repeats"]) == 2
        assert case["warmup"]["excluded_from_summaries"] is True

    blob = json.dumps(result)
    assert "cupy" not in blob.lower()
    reloaded = json.loads(Path(result["report_files"]["json"]).read_text(encoding="utf-8"))
    assert reloaded["experiment_id"] == result["experiment_id"]
    with Path(result["report_files"]["csv"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["coupling_mode"] for row in rows} == {"dense", "sparse"}
    assert all(row["exact_reversal_passed"] == "true" for row in rows)
    assert all(row["gpu_compute_used"] == "false" for row in rows)
    assert all(row["estimated_peak_bytes"] for row in rows)


def re_commit(commit: str | None) -> bool:
    return bool(commit) and len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)

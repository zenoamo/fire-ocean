"""Phase 2: provenance, scaling, validation, and reports.

Tests write only under pytest's temporary directory. The Phase 1
measurement files under oku_lab/reports are read and hashed, then left
byte-for-byte as they were.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import pytest

from oku_lab.analysis.records import raw_records, resolve_record
from oku_lab.analysis.report import write_reports
from oku_lab.analysis.scaling import analyze_experiment
from oku_lab.analysis.statistics import describe_summary
from oku_lab.analysis.validation import (
    duplicate_id_issues,
    validate_csv_against_json,
    validate_experiment,
)
from oku_lab.benchmarks.reservoir import run_profile
from oku_lab.core.experiment import export_csv
from oku_lab.core.metrics import summarize
from oku_lab.core.system_info import _git_info, _git_unavailable, sha256_file
from oku_lab.scripts.analyze import main as analyze_main
from oku_lab.scripts.report import main as report_main
from oku_lab.scripts.run_all import main as run_all_main
from oku_lab.scripts.run_scale import main as scale_main
from oku_lab.scripts.validate import main as validate_main

PHASE1_JSON = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "oku-20261212T092914576789Z-75403aba8446.json"
)
PHASE1_JSON_SHA256 = "cf2b00753f0e9fcb5d25bad545b6f29c078807fd6526f4f90e4c0a0031c6b918"
PHASE1_CSV_SHA256 = "88936bcd4b694176a2eeb4475d5c2d012e5379708392f4f27a2171ffb2dc8f8e"
SECRET = "SECRET-TOKEN-DO-NOT-STORE"


def _summary(values: list[float]) -> dict:
    return {"values": values, "summary": summarize(values).as_dict()}


def _case(
    n: int,
    coupling: str,
    *,
    steps: int,
    repeats: int = 1,
    elapsed: float = 1.0,
    status: str = "completed",
) -> dict:
    bits = 2 * n * steps
    total_nodes = 2 * n
    body = {
        "status": status,
        "n_per_block": n,
        "total_reservoir_nodes": total_nodes,
        "node_count": total_nodes,
        "coupling_mode": coupling,
        "steps": steps,
        "repeats": repeats,
        "warmup_runs": 1,
        "random_seed": 0,
        "input_dim": 4,
        "fan_in": 8,
        "reservoir_parameters": {"leak": 1},
        "compute_backend": "numpy",
        "gpu_compute_used": False,
    }
    if status != "completed":
        body["abort_reason"] = "estimated peak exceeds the safety limit"
        body["abort_stage"] = "preflight"
        body["forward"] = None
        body["reverse"] = None
        body["initialization_time_s"] = None
        body["entropy_tape"] = None
        body["exact_reversal"] = None
        body["peak_memory"] = None
        body["memory_estimate"] = {"model": {"kind": "estimated", "estimated_peak_bytes": 10}}
        return body
    elapsed_values = [elapsed] * repeats
    body["forward"] = {
        "execution_time_s": _summary(elapsed_values),
        "milliseconds_per_step": _summary([value * 1000.0 / steps for value in elapsed_values]),
        "steps_per_second": _summary([steps / value for value in elapsed_values]),
    }
    body["reverse"] = {
        "execution_time_s": _summary(elapsed_values),
        "milliseconds_per_step": _summary([value * 1000.0 / steps for value in elapsed_values]),
        "steps_per_second": _summary([steps / value for value in elapsed_values]),
    }
    body["initialization_time_s"] = _summary([0.1])
    body["entropy_tape"] = {
        "total_bits": _summary([float(bits)] * repeats),
        "bits_per_node_per_step": {
            **_summary([bits / (total_nodes * steps)] * repeats),
            "derivation": "tape_bits / (total_reservoir_nodes * steps)",
        },
        "bits_per_block_node_per_step": {
            **_summary([bits / (n * steps)] * repeats),
            "derivation": "tape_bits / (n_per_block * steps)",
        },
    }
    body["peak_memory"] = {
        "kind": "measured",
        "peak_rss_bytes": 1000,
        "baseline_rss_bytes": 400,
        "rss_delta_bytes": 600,
    }
    body["memory_estimate"] = {"model": {"kind": "estimated", "estimated_peak_bytes": 2000}}
    body["exact_reversal"] = {
        "passed": True,
        "successes": repeats,
        "requested_repeats": repeats,
        "finished_repeats": repeats,
        "success_rate": 1.0,
        "per_repeat": [True] * repeats,
    }
    return body


def _duplicate(n: int) -> dict:
    case = _case(n, "sparse", steps=10, elapsed=1.0)
    case["random_seed"] = 9
    return case


def _record(cases: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["status"]] = counts.get(case["status"], 0) + 1
    return {
        "experiment_id": "oku-20260101T000000000000Z-abc123abc123",
        "timestamp": "2026-01-01T00:00:00.000000Z",
        "benchmark_name": "reservoir",
        "compute_backend": "numpy",
        "gpu_compute_used": False,
        "schema_version": 1,
        "phase": 1,
        "case_status_counts": counts,
        "cases": cases,
    }


def test_dirty_git_records_paths_and_diff_hash_without_file_text(tmp_path: Path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=oku@example.com", "-c", "user.name=OKU", "commit", "-m", "init"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    tracked.write_text(f"base\n{SECRET}\n", encoding="utf-8")
    (tmp_path / "secret-untracked.txt").write_text(f"{SECRET}\n", encoding="utf-8")
    info = _git_info(tmp_path)
    assert SECRET not in json.dumps(info)
    assert info["dirty"] is True
    assert info["commit"]
    paths = {item["path"] for item in info["changed_files"]}
    assert "tracked.txt" in paths
    assert "secret-untracked.txt" in paths
    diff = subprocess.run(["git", "diff", "HEAD"], cwd=tmp_path, check=True, capture_output=True)
    assert hashlib.sha256(diff.stdout).hexdigest() == info["diff"]["sha256"]
    assert "Diff text is not stored" in info["diff"]["note"]


def test_git_unavailable_returns_an_error(monkeypatch, tmp_path: Path):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("git missing")

    monkeypatch.setattr("oku_lab.core.system_info._capture", missing)
    info = _git_info(tmp_path)
    assert info["commit"] is None
    assert info["dirty"] is None
    assert "git missing" in info["error"]
    assert info["changed_files"] == []
    assert info["diff"]["sha256"] is None


def test_run_records_metadata_when_git_is_missing(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "oku_lab.core.system_info._git_info",
        lambda _root: _git_unavailable("git missing"),
    )
    result = run_profile(
        "reservoir_smoke",
        output_dir=tmp_path,
        coupling="dense",
        write=True,
        log=lambda _message: None,
    )
    assert result["status"] == "finished"
    assert result["phase"] == 1
    assert result["compute_backend"] == "numpy"
    assert result["gpu_compute_used"] is False
    assert result["git_commit"] is None
    assert result["git_dirty"] is None
    provenance = result["reproducibility"]
    assert provenance["python"]["version"]
    assert provenance["python"]["executable"]
    assert provenance["os"]["system"]
    assert provenance["os"]["version"]
    assert provenance["cpu"]["logical"]
    assert provenance["numpy_version"]
    assert provenance["compute_backend"] == "numpy"
    assert provenance["gpu_compute_used"] is False
    assert provenance["git_diff_sha256"] is None
    assert provenance["profile_sha256"] == sha256_file(Path(result["benchmark_configuration"]["profile_path"]))
    assert provenance["configuration_snapshot"] == "benchmark_configuration"
    assert result["benchmark_configuration"]["profile"]["cases"]
    assert result["started_at"] == result["timestamp"]
    assert result["finished_at"]
    assert provenance["finished_at"] == result["finished_at"]
    assert result["case_status_counts"] == {"completed": 1}
    raw = Path(result["report_files"]["json"]).read_bytes()
    assert validate_experiment(result) == []
    written = write_reports(result, tmp_path / "analysis")
    markdown = written["markdown"].read_text(encoding="utf-8")
    assert result["experiment_id"] in markdown
    assert "No confidence interval" in markdown
    assert "2 * n_per_block" in markdown
    assert Path(result["report_files"]["json"]).read_bytes() == raw
    assert report_main([result["report_files"]["json"], "--output-dir", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / f"{result['experiment_id']}.analysis.md").is_file()
    assert analyze_main([result["report_files"]["json"]]) == 0


def test_scaling_skips_mismatched_conditions_and_keeps_tape_denominators():
    cases = [
        _case(32, "sparse", steps=10, elapsed=1.0),
        _case(64, "sparse", steps=10, elapsed=2.0),
        _case(16, "sparse", steps=10, repeats=2, elapsed=1.0),
        _case(128, "sparse", steps=20, elapsed=4.0),
        _case(32, "dense", steps=10, elapsed=3.0),
        _case(256, "sparse", steps=10, status="aborted"),
        _duplicate(8),
        _duplicate(8),
    ]
    analysis = analyze_experiment(_record(cases))
    groups = analysis["scaling_efficiency"]["groups"]
    assert len(groups) == 1
    group = groups[0]
    assert group["condition"]["coupling_mode"] == "sparse"
    assert group["condition"]["steps"] == 10
    assert group["n_ref"] == 32
    pair = group["pairs"][0]
    assert pair["n_per_block"] == 64
    assert pair["node_ratio"]["value"] == 2
    assert pair["time"]["forward_time_s"]["linear_scaling_ratio"]["value"] == pytest.approx(1)
    assert pair["time"]["forward_time_s"]["quadratic_scaling_ratio"]["value"] == pytest.approx(0.5)
    tape_points = {point["n_per_block"]: point for point in analysis["tape_scaling"]["groups"][0]["points"]}
    assert tape_points[32]["bits_per_node_per_step"]["value"] == pytest.approx(1)
    assert tape_points[32]["bits_per_block_node_per_step"]["value"] == pytest.approx(2)
    assert "2 * n_per_block" in tape_points[32]["bits_per_node_per_step"]["derivation"]
    assert tape_points[32]["bits_per_node_per_step"]["derivation"] != tape_points[32]["bits_per_block_node_per_step"]["derivation"]
    excluded = analysis["scaling_efficiency"]["excluded"]
    by_n = {(item.get("coupling_mode"), item.get("n_per_block")): item for item in excluded if "n_per_block" in item}
    assert "steps" in by_n[("sparse", 128)]["differing_fields"]
    assert by_n[("sparse", 128)]["reason"].startswith("Not compared because these fields differ:")
    assert "repeats" in by_n[("sparse", 16)]["differing_fields"]
    assert by_n[("sparse", 256)]["status"] == "aborted"
    assert any("Duplicate n_per_block" in item["reason"] for item in excluded)
    assert analysis["performance_scaling"]["by_coupling"]["sparse"]["conditions_uniform"] is False
    compared = analysis["dense_sparse"]["comparisons"]
    assert [row["n_per_block"] for row in compared] == [32]
    assert compared[0]["forward_time_ratio_dense_over_sparse"]["value"] == pytest.approx(3)
    stats = next(
        item
        for item in analysis["statistics"]
        if item["coupling_mode"] == "sparse" and item["n_per_block"] == 32
    )
    assert stats["forward_time_s"]["stdev"] is None
    assert stats["forward_time_s"]["confidence_interval"] is None
    assert stats["forward_time_s"]["significance_test"] is None


def test_statistics_null_stdev_for_one_repeat_and_no_interval():
    one = describe_summary(summarize([4.0]).as_dict())
    assert one["stdev"] is None
    assert one["coefficient_of_variation"] is None
    assert one["confidence_interval"] is None
    assert one["significance_test"] is None
    assert any(warning["code"] == "single_observation" for warning in one["warnings"])
    two = describe_summary(summarize([1.0, 3.0]).as_dict())
    assert two["stdev"] == pytest.approx(math.sqrt(2))
    assert two["mean"] == pytest.approx(2)
    assert two["coefficient_of_variation"]["value"] == pytest.approx(math.sqrt(2) / 2)
    assert two["confidence_interval"] is None
    assert any(warning["code"] == "high_coefficient_of_variation" for warning in two["warnings"])
    assert "not a significance test" in two["warnings"][-1]["message"]


def test_validation_rejects_a_published_measurement_on_an_abort():
    case = _case(8, "dense", steps=4, status="aborted")
    case["forward"] = {"execution_time_s": {"values": [1.0]}}
    record = _record([case])
    before = json.dumps(record)
    issues = validate_experiment(record)
    assert json.dumps(record) == before
    assert any(issue.path.endswith(".forward") and "must not publish" in issue.message for issue in issues)
    runtime = _case(8, "dense", steps=4, status="aborted")
    runtime["abort_stage"] = "runtime"
    runtime["initialization_time_s"] = _summary([0.2])
    runtime["peak_memory"] = {
        "kind": "measured",
        "peak_rss_bytes": 50,
        "baseline_rss_bytes": 40,
        "rss_delta_bytes": 10,
    }
    assert validate_experiment(_record([runtime])) == []
    runtime["forward"] = {"execution_time_s": {"values": [1.0]}}
    assert any("unfinished series" in issue.message for issue in validate_experiment(_record([runtime])))


def test_json_csv_mismatch_and_duplicate_ids(tmp_path: Path):
    record = _record([_case(4, "sparse", steps=4, status="aborted")])
    csv_path = export_csv(record, tmp_path / "oku-row.csv")
    assert validate_csv_against_json(record, csv_path) == []
    text = csv_path.read_text(encoding="utf-8").replace("aborted", "completed")
    csv_path.write_text(text, encoding="utf-8")
    issues = validate_csv_against_json(record, csv_path)
    assert issues
    assert any("status" in issue.path for issue in issues)
    duplicates = duplicate_id_issues(
        [
            ("a.json", {"experiment_id": record["experiment_id"]}),
            ("b.json", {"experiment_id": record["experiment_id"]}),
        ]
    )
    assert duplicates
    assert "duplicate experiment_id" in duplicates[0].message


def test_existing_cli_and_new_cli_exit_codes(tmp_path: Path):
    assert scale_main(["--profile", "not-a-profile"]) == 2
    assert scale_main(["--profile", "reservoir_smoke", "--max-nodes", "1"]) == 2
    assert run_all_main(["--profile", "not-a-profile"]) == 2
    assert validate_main(["--reports-dir", str(tmp_path)]) == 2
    assert report_main([str(tmp_path / "missing.json")]) == 2
    with pytest.raises(SystemExit) as caught:
        validate_main(["--not-an-argument"])
    assert caught.value.code == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{}\n", encoding="utf-8")
    out = tmp_path / "out"
    assert validate_main([str(bad)]) == 1
    assert report_main([str(bad), "--output-dir", str(out)]) == 1
    assert not out.exists()
    analysis = tmp_path / "oku-20260101T000000000000Z-abc123abc123.analysis.json"
    raw = tmp_path / "oku-20260101T000000000000Z-abc123abc123.json"
    analysis.write_text("{}\n", encoding="utf-8")
    raw.write_text("{}\n", encoding="utf-8")
    assert raw_records(tmp_path) == [raw]
    assert resolve_record(None, tmp_path) == raw


def test_phase1_record_validates_and_stays_unchanged(tmp_path: Path):
    raw = PHASE1_JSON.read_bytes()
    csv_path = PHASE1_JSON.with_suffix(".csv")
    csv_bytes = csv_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PHASE1_JSON_SHA256
    assert hashlib.sha256(csv_bytes).hexdigest() == PHASE1_CSV_SHA256
    record = json.loads(raw)
    issues = validate_experiment(record)
    assert issues == []
    assert validate_csv_against_json(record, csv_path) == []
    written = write_reports(record, tmp_path)
    markdown = written["markdown"].read_text(encoding="utf-8")
    assert record["experiment_id"] in markdown
    assert "gpu_compute_used: False" in markdown
    analysis = json.loads(written["json"].read_text(encoding="utf-8"))
    assert analysis["kind"] == "oku_analysis"
    assert analysis["phase"] == 2
    assert validate_experiment(analysis)[0].message.startswith("this file is an analysis")
    assert PHASE1_JSON.read_bytes() == raw
    assert csv_path.read_bytes() == csv_bytes

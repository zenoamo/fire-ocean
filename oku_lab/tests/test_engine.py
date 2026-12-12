"""Engine units: statistics, identity, memory preflight, host version parse."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from oku_lab.core.experiment import new_experiment_id
from oku_lab.core.metrics import milliseconds_per_step, steps_per_second, summarize
from oku_lab.core.runner import RssMonitor, decide_memory
from oku_lab.core.system_info import read_project_version


def test_single_observation_has_null_stdev():
    summary = summarize([1.5])
    assert summary.count == 1
    assert summary.mean == 1.5
    assert summary.median == 1.5
    assert summary.stdev is None
    assert summary.as_dict()["stdev"] is None
    assert summary.kind == "measured"


def test_sample_stdev_uses_n_minus_one():
    summary = summarize([1.0, 3.0], kind="derived")
    assert summary.mean == 2.0
    assert summary.median == 2.0
    assert summary.minimum == 1.0
    assert summary.maximum == 3.0
    assert summary.stdev == pytest.approx(math.sqrt(2.0))
    assert summary.kind == "derived"


def test_summarize_rejects_empty_and_non_finite():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([float("nan")])
    with pytest.raises(ValueError):
        summarize([1.0], kind="guess")


def test_throughput_is_null_when_elapsed_is_zero():
    assert milliseconds_per_step(0.2, 4) == pytest.approx(50.0)
    assert steps_per_second(2.0, 4) == pytest.approx(2.0)
    assert steps_per_second(0.0, 4) is None
    with pytest.raises(ValueError):
        steps_per_second(-1.0, 4)


def test_experiment_ids_are_unique_and_shaped():
    ids = {new_experiment_id() for _ in range(200)}
    assert len(ids) == 200
    assert re.fullmatch(r"oku-\d{8}T\d{12}Z-[0-9a-f]{12}", new_experiment_id())


def test_memory_decision_boundary():
    allowed = decide_memory(100, safety_fraction=0.5, available_bytes=200)
    assert allowed.allowed is True
    assert allowed.safety_limit_bytes == 100
    assert allowed.available_source == "caller"
    blocked = decide_memory(101, safety_fraction=0.5, available_bytes=200)
    assert blocked.allowed is False
    assert "not a measurement" in blocked.reason
    assert "not started" in blocked.reason
    assert blocked.as_dict()["estimated_peak_bytes"]["kind"] == "estimated"
    assert blocked.as_dict()["available_bytes"]["kind"] == "measured"
    assert blocked.as_dict()["safety_limit_bytes"]["kind"] == "derived"


def test_memory_decision_rejects_bad_inputs():
    with pytest.raises(ValueError):
        decide_memory(10, safety_fraction=0.0, available_bytes=10)
    with pytest.raises(ValueError):
        decide_memory(-1, safety_fraction=0.5, available_bytes=10)
    with pytest.raises(ValueError):
        decide_memory(True, safety_fraction=0.5, available_bytes=10)


def test_project_version_reads_project_table_only(tmp_path: Path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\nversion = "9.8.7"\n\n[tool.demo]\nversion = "0.0.1"\n',
        encoding="utf-8",
    )
    assert read_project_version(pyproject) == "9.8.7"
    real = Path(__file__).resolve().parents[2] / "pyproject.toml"
    assert re.fullmatch(r"\d+\.\d+\.\d+", read_project_version(real) or "")


def test_rss_monitor_records_a_measured_lower_bound():
    with RssMonitor(0.01) as monitor:
        _hold = bytearray(1_000_000)
        monitor.checkpoint()
        del _hold
    report = monitor.as_dict()
    assert report["kind"] == "measured"
    assert report["sample_count"] >= 2
    assert report["peak_rss_bytes"] >= report["baseline_rss_bytes"]
    assert report["sampler_joined"] is True
    assert "lower bound" in report["limitation"]

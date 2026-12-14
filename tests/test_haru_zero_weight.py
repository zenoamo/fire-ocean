"""Zero-weight declaration audit tests."""

from pathlib import Path

from fire_ocean.haru_zero_weight import (
    audit_model_files,
    audit_package,
    run_audit,
)

REPO = Path(__file__).resolve().parents[1]


def test_haru_has_zero_learned_parameters():
    audit = run_audit(REPO)
    assert audit.learned_parameters == 0
    assert audit.banned_imports_found == []
    assert audit.banned_calls_found == []
    assert audit.model_files_found == []
    assert audit.ok
    assert audit.modules_scanned >= 20


def test_audit_detects_ml_import(tmp_path):
    pkg = tmp_path / "fire_ocean"
    pkg.mkdir()
    (pkg / "haru_fake.py").write_text(
        "import torch\nx = torch.load('m.pt')\n", encoding="utf-8")
    audit = audit_package(pkg)
    assert not audit.ok
    assert audit.banned_imports_found
    assert audit.banned_calls_found


def test_audit_detects_model_files(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    assert audit_model_files(tmp_path) == ["model.safetensors"]


def test_human_prior_is_counted_not_hidden():
    audit = run_audit(REPO)
    # Cue lexicons are prior knowledge; the audit must surface
    # their size instead of pretending there is none.
    assert audit.string_constants > 1000
    assert audit.numeric_constants > 0

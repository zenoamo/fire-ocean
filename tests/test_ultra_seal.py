"""Ultra Seal tests.  Synthetic dummy sealed sets only (tmp dirs)."""

import json

import pytest

from fire_ocean.ultra_seal import (
    AggregateRejected,
    BudgetExceeded,
    Ledger,
    LedgerTampered,
    ManifestMismatch,
    UltraSealError,
    create_manifest,
    load_manifest,
    record_backfilled_evaluation,
    run_sealed_evaluation,
    sanitize_aggregate,
    save_manifest,
    verify_manifest,
    verify_seal,
)


@pytest.fixture()
def sealed(tmp_path):
    directory = tmp_path / "sealed"
    directory.mkdir()
    (directory / "case_a.txt").write_text("dummy case alpha\n", encoding="utf-8")
    (directory / "case_b.txt").write_text("dummy case beta\n", encoding="utf-8")
    sub = directory / "sub"
    sub.mkdir()
    (sub / "case_c.txt").write_text("dummy case gamma\n", encoding="utf-8")
    return directory


@pytest.fixture()
def manifest(sealed):
    return create_manifest(sealed, seal_id="dummy-seal-v1")


def test_manifest_round_trip(sealed, manifest, tmp_path):
    assert manifest["file_count"] == 3
    assert manifest["total_bytes"] > 0
    assert [f["path"] for f in manifest["files"]] == [
        "case_a.txt", "case_b.txt", "sub/case_c.txt"]
    # No content anywhere in the manifest.
    blob = json.dumps(manifest)
    assert "dummy case" not in blob
    path = save_manifest(manifest, tmp_path / "manifest.json")
    loaded = load_manifest(path)
    assert loaded == manifest
    result = verify_manifest(loaded, sealed)
    assert result["ok"] is True
    assert result["mismatched"] == result["missing"] == result["added"] == []


def test_manifest_is_deterministic(sealed):
    first = create_manifest(sealed, now="2026-01-01T00:00:00+00:00")
    second = create_manifest(sealed, now="2026-01-01T00:00:00+00:00")
    assert first == second
    assert first["seal_id"].startswith("seal-")


def test_tamper_detection(sealed, manifest):
    (sealed / "case_a.txt").write_text("tampered\n", encoding="utf-8")
    result = verify_manifest(manifest, sealed)
    assert result["ok"] is False
    assert result["mismatched"] == ["case_a.txt"]
    assert result["aggregate_match"] is False


def test_missing_and_added_detection(sealed, manifest):
    (sealed / "case_b.txt").unlink()
    (sealed / "extra.txt").write_text("extra\n", encoding="utf-8")
    result = verify_manifest(manifest, sealed)
    assert result["ok"] is False
    assert result["missing"] == ["case_b.txt"]
    assert result["added"] == ["extra.txt"]


def test_manifest_self_tamper_detection(sealed, manifest):
    forged = dict(manifest, file_count=99)
    result = verify_manifest(forged, sealed)
    assert result["ok"] is False
    assert result["manifest_hash_ok"] is False


def test_symlink_refused(sealed, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (sealed / "link.txt").symlink_to(outside)
    with pytest.raises(UltraSealError):
        create_manifest(sealed)


def _evaluator(_directory):
    return {"cases": 3, "recovered": 2, "verdict": "partial",
            "gate": {"PASS": 2, "HOLD": 1}}


def test_run_sealed_evaluation_records_ledger(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    result = run_sealed_evaluation(
        sealed, _evaluator, manifest=manifest, ledger_path=ledger_path,
        budget=2, evaluator_label="dummy-eval")
    assert result["run_index"] == 1
    assert result["budget_remaining"] == 1
    assert result["aggregate"]["recovered"] == 2
    ledger = Ledger(ledger_path)
    assert ledger.verify_chain()["ok"] is True
    assert ledger.evaluation_count("dummy-seal-v1") == 1
    kinds = [e["kind"] for e in ledger.entries()]
    assert kinds == ["access", "evaluation"]


def test_budget_refusal_and_access_log(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    for _ in range(2):
        run_sealed_evaluation(
            sealed, _evaluator, manifest=manifest,
            ledger_path=ledger_path, budget=2)
    with pytest.raises(BudgetExceeded):
        run_sealed_evaluation(
            sealed, _evaluator, manifest=manifest,
            ledger_path=ledger_path, budget=2)
    ledger = Ledger(ledger_path)
    assert ledger.evaluation_count("dummy-seal-v1") == 2
    outcomes = [e.get("outcome") for e in ledger.entries()
                if e["kind"] == "access"]
    assert "refused_budget" in outcomes
    assert ledger.verify_chain()["ok"] is True


def test_manifest_mismatch_refuses_without_budget(sealed, manifest, tmp_path):
    (sealed / "case_a.txt").write_text("tampered\n", encoding="utf-8")
    ledger_path = tmp_path / "ledger.jsonl"
    called = []
    with pytest.raises(ManifestMismatch):
        run_sealed_evaluation(
            sealed, lambda d: called.append(d) or {},
            manifest=manifest, ledger_path=ledger_path, budget=2)
    assert called == []  # evaluator never touched the sealed set
    ledger = Ledger(ledger_path)
    assert ledger.evaluation_count("dummy-seal-v1") == 0
    assert ledger.entries()[-1]["outcome"] == "manifest_mismatch"


def test_sanitization_rejects_text():
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"note": "this is a long sentence of case text"})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"note": "短い文。"})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"nested": {"deep": {"deeper": {"x": 1}}}})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"blob": b"bytes"})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"value": float("nan")})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate({"bad key!": 1})
    with pytest.raises(AggregateRejected):
        sanitize_aggregate([1, 2, 3])
    clean = sanitize_aggregate(
        {"recovered": 16, "total": 24, "rate": 0.667,
         "verdicts": ["full", "partial", "abstain"], "gate_PASS": 8})
    assert clean["recovered"] == 16


def test_rejected_output_still_consumes_budget(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    with pytest.raises(AggregateRejected):
        run_sealed_evaluation(
            sealed,
            lambda d: {"leak": "a long string that looks like case content"},
            manifest=manifest, ledger_path=ledger_path, budget=2)
    ledger = Ledger(ledger_path)
    assert ledger.evaluation_count("dummy-seal-v1") == 1
    entry = [e for e in ledger.entries() if e["kind"] == "evaluation"][0]
    assert entry["outcome"] == "rejected_output"
    assert entry["aggregate"] is None


def test_evaluator_error_still_consumes_budget(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"

    def boom(_directory):
        raise RuntimeError("evaluator crashed")

    with pytest.raises(RuntimeError):
        run_sealed_evaluation(
            sealed, boom, manifest=manifest, ledger_path=ledger_path,
            budget=2)
    assert Ledger(ledger_path).evaluation_count("dummy-seal-v1") == 1


def test_hash_chain_tamper_detection(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    run_sealed_evaluation(
        sealed, _evaluator, manifest=manifest, ledger_path=ledger_path,
        budget=2)
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[-1])
    entry["aggregate"]["recovered"] = 3  # inflate the score
    lines[-1] = json.dumps(entry, sort_keys=True)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ledger = Ledger(ledger_path)
    chain = ledger.verify_chain()
    assert chain["ok"] is False
    assert chain["broken_at"] == len(lines) - 1
    # A tampered ledger refuses further evaluations.
    with pytest.raises(LedgerTampered):
        run_sealed_evaluation(
            sealed, _evaluator, manifest=manifest,
            ledger_path=ledger_path, budget=2)


def test_verify_seal_logs_access(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    result = verify_seal(manifest, sealed, ledger_path=ledger_path)
    assert result["ok"] is True
    (sealed / "case_a.txt").write_text("tampered\n", encoding="utf-8")
    result = verify_seal(manifest, sealed, ledger_path=ledger_path)
    assert result["ok"] is False
    outcomes = [e["outcome"] for e in Ledger(ledger_path).entries()]
    assert outcomes == ["manifest_ok", "manifest_mismatch"]


def test_backfill_recorded_once(sealed, manifest, tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    entry = record_backfilled_evaluation(
        ledger_path, manifest=manifest, evaluator_label="dummy-eval",
        aggregate={"recovered": 2, "total": 3},
        timestamp="2026-01-01T00:00:00+00:00")
    assert entry["run_index"] == 1
    assert entry["backfilled"] is True
    with pytest.raises(UltraSealError):
        record_backfilled_evaluation(
            ledger_path, manifest=manifest, evaluator_label="dummy-eval",
            aggregate={"recovered": 2, "total": 3},
            timestamp="2026-01-01T00:00:00+00:00")
    # Backfill consumes budget like any other run.
    result = run_sealed_evaluation(
        sealed, _evaluator, manifest=manifest, ledger_path=ledger_path,
        budget=2)
    assert result["run_index"] == 2
    assert result["budget_remaining"] == 0

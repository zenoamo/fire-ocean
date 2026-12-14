"""HARU layers 8 (learning) and 9 (planning), new 2026-12-14.

Invented sentences only; no sealed held-out material.  Checks
the proposal lifecycle (no approval before evaluation, no
application before approval, apply never mutates cue tables,
rollback), failure classification, ledger checkpoint/restore,
task dependencies/cycles/retries/suspend-resume/checkpoint,
and verdict -> investigation task generation.
"""

import copy
import json

import pytest

from fire_ocean.haru_gate import GateCheck, GateRefusal, GateReport
from fire_ocean.haru_language import HEARSAY_CUES
from fire_ocean.haru_learning import (
    FailureCategory,
    FailureOrigin,
    LifecycleError,
    ProposalLedger,
    ProposalStatus,
    classify_failure,
    evaluate_proposal,
    generate_regression_test_spec,
)
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_planning import (
    PlanError,
    Planner,
    Task,
    TaskState,
    tasks_from_contradiction,
    tasks_from_verdict,
)


def _ledger_with_proposal():
    ledger = ProposalLedger()
    failure = ledger.record_confident_error(
        "扉が開いたとの噂だ。",
        detail="hearsay cue との噂だ was asserted as fact",
        evidence_ids=["ev:example"],
        expected_kind="reported",
        observed="asserted")
    proposal = ledger.propose_cue_addition(
        [failure.failure_id], "との噂だ", table="HEARSAY_CUES",
        rationale="invented hearsay form", proposed_by="proposer")
    return ledger, failure, proposal


def _improving(_proposal):
    return {"before": {"pass": 8, "fail": 2},
            "after": {"pass": 10, "fail": 0}}


# -- layer 8: classification and capture ------------------------------------


def test_failure_classification():
    assert classify_failure(
        FailureOrigin.GATE_REFUSAL,
        check_names=["independence_accounting"],
    ) is FailureCategory.PROVENANCE
    assert classify_failure(
        FailureOrigin.GATE_REFUSAL,
        check_names=["reference_discipline"],
    ) is FailureCategory.REFERENCE
    assert classify_failure(
        FailureOrigin.CONTRADICTION,
    ) is FailureCategory.CONTRADICTION
    assert classify_failure(
        FailureOrigin.CONFIDENT_ERROR,
        detail="negation scope covered the wrong clause",
    ) is FailureCategory.SCOPE_ERROR
    assert classify_failure(
        FailureOrigin.CONFIDENT_ERROR,
        detail="hearsay cue was missed",
    ) is FailureCategory.CUE_GAP
    assert classify_failure(
        FailureOrigin.CORRECTION, detail="typo fixed",
    ) is FailureCategory.OTHER


def test_record_gate_refusal_from_memory():
    memory = HaruMemory()
    ledger = ProposalLedger()
    with pytest.raises(GateRefusal) as excinfo:
        memory.add("。")
    record = ledger.record_gate_refusal(excinfo.value, "。")
    assert record.origin is FailureOrigin.GATE_REFUSAL
    assert record.gate_decision == "HOLD"
    assert record.check_names  # blocking checks captured
    assert record.sequence == 0


def test_record_gate_refusal_rejects_pass_report():
    ledger = ProposalLedger()
    report = GateReport(
        decision="PASS",
        checks=(GateCheck("x", "PASS"),))
    with pytest.raises(ValueError):
        ledger.record_gate_refusal(report, "扉は開いた。")


def test_record_contradiction_and_correction():
    ledger = ProposalLedger()
    contradiction = ledger.record_contradiction(
        {"subject": "扉", "content": "開いた",
         "positive_evidence_ids": ["ev:a"],
         "negative_evidence_ids": ["ev:b"],
         "status": "AMBIGUOUS_HELD"},
        source_text="扉は開いた。扉は開かなかった。")
    assert contradiction.category is FailureCategory.CONTRADICTION
    assert contradiction.evidence_ids == ("ev:a", "ev:b")
    correction = ledger.record_correction(
        "扉は開かなかった。", superseded_record_id="ev:a#0")
    assert correction.origin is FailureOrigin.CORRECTION
    assert "ev:a#0" in correction.detail
    assert [f.sequence for f in ledger.failures] == [0, 1]


def test_regression_spec_is_data_only():
    _ledger, failure, _proposal = _ledger_with_proposal()
    spec = generate_regression_test_spec(failure)
    assert spec["input_text"] == "扉が開いたとの噂だ。"
    assert spec["expected_kind"] == "reported"
    assert spec["assertion"] == "kind_status_match"
    assert spec["executable"] is False
    assert spec["sealed"] is False
    json.dumps(spec)  # plain JSON data

    ledger = ProposalLedger()
    bare = ledger.record_failure(
        FailureOrigin.OTHER, "何か起きた。")
    bare_spec = generate_regression_test_spec(bare)
    assert bare_spec["needs_expected"] is True
    assert bare_spec["assertion"] == "manual_review"
    assert bare_spec["expected_kind"] is None


# -- layer 8: proposal lifecycle ---------------------------------------------


def test_cannot_approve_unevaluated():
    ledger, _failure, proposal = _ledger_with_proposal()
    with pytest.raises(LifecycleError):
        ledger.approve(proposal.proposal_id, "approver")
    assert ledger.proposal(proposal.proposal_id).status \
        is ProposalStatus.PROPOSED


def test_cannot_apply_unapproved():
    ledger, _failure, proposal = _ledger_with_proposal()
    with pytest.raises(LifecycleError):
        ledger.apply(proposal.proposal_id, "human", "v-test")
    ledger.evaluate(proposal.proposal_id, _improving,
                    regression_set_id="invented-regression")
    # Evaluated is still not approved.
    with pytest.raises(LifecycleError):
        ledger.apply(proposal.proposal_id, "human", "v-test")


def test_full_lifecycle_apply_does_not_mutate_cue_table():
    ledger, _failure, proposal = _ledger_with_proposal()
    assert "との噂だ" not in HEARSAY_CUES
    evaluation = ledger.evaluate(
        proposal.proposal_id, _improving,
        regression_set_id="invented-regression")
    assert evaluation.delta_pass == 2
    assert evaluation.delta_fail == -2
    assert evaluation.improved and not evaluation.regressed
    approved = ledger.approve(proposal.proposal_id, "approver")
    assert approved.status is ProposalStatus.APPROVED
    applied = ledger.apply(
        proposal.proposal_id, "human", "commit-example")
    assert applied.status is ProposalStatus.APPLIED
    assert applied.version_tag == "commit-example"
    # The boundary: apply() recorded the human change only.
    assert "との噂だ" not in HEARSAY_CUES
    assert ledger.stats()["automatic_self_modification"] is False


def test_rollback_records_revert_and_is_terminal():
    ledger, _failure, proposal = _ledger_with_proposal()
    with pytest.raises(LifecycleError):
        ledger.rollback(proposal.proposal_id, "human", "too soon")
    ledger.evaluate(proposal.proposal_id, _improving)
    ledger.approve(proposal.proposal_id, "approver")
    ledger.apply(proposal.proposal_id, "human", "commit-example")
    rolled = ledger.rollback(
        proposal.proposal_id, "human", "regression in the wild")
    assert rolled.status is ProposalStatus.ROLLED_BACK
    assert rolled.rollback_reason == "regression in the wild"
    with pytest.raises(LifecycleError):
        ledger.apply(proposal.proposal_id, "human", "again")


def test_reject_lifecycle():
    ledger, _failure, proposal = _ledger_with_proposal()
    rejected = ledger.reject(
        proposal.proposal_id, "reviewer", "not a real cue")
    assert rejected.status is ProposalStatus.REJECTED
    with pytest.raises(LifecycleError):
        ledger.evaluate(proposal.proposal_id, _improving)
    with pytest.raises(LifecycleError):
        ledger.approve(proposal.proposal_id, "approver")


def test_no_self_approval():
    ledger, _failure, proposal = _ledger_with_proposal()
    ledger.evaluate(proposal.proposal_id, _improving)
    with pytest.raises(LifecycleError):
        ledger.approve(proposal.proposal_id, "proposer")


def test_regressed_evaluation_needs_override_reason():
    ledger, _failure, proposal = _ledger_with_proposal()
    ledger.evaluate(
        proposal.proposal_id,
        lambda _p: ((9, 1), (7, 3)),
        regression_set_id="invented-regression")
    with pytest.raises(LifecycleError):
        ledger.approve(proposal.proposal_id, "approver")
    approved = ledger.approve(
        proposal.proposal_id, "approver",
        override_reason="known trade-off, documented")
    assert approved.approval_override_reason


def test_evaluation_validation_leaves_proposal_unchanged():
    ledger, _failure, proposal = _ledger_with_proposal()
    # Mismatched totals: not the same regression set.
    with pytest.raises(ValueError):
        ledger.evaluate(
            proposal.proposal_id,
            lambda _p: {"before": {"pass": 1, "fail": 0},
                        "after": {"pass": 2, "fail": 0}})
    # Empty set is not a comparison.
    with pytest.raises(ValueError):
        ledger.evaluate(proposal.proposal_id,
                        lambda _p: ((0, 0), (0, 0)))
    # Sealed sets are refused outright.
    with pytest.raises(LifecycleError):
        ledger.evaluate(proposal.proposal_id, _improving,
                        sealed=True)
    # A raising regression fn changes nothing.
    def boom(_p):
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        ledger.evaluate(proposal.proposal_id, boom)
    current = ledger.proposal(proposal.proposal_id)
    assert current.status is ProposalStatus.PROPOSED
    assert current.evaluations == ()


def test_evaluate_proposal_standalone_and_copy_isolation():
    ledger, _failure, proposal = _ledger_with_proposal()
    # Mutating a returned copy cannot rewrite ledger state.
    proposal.status = ProposalStatus.APPLIED
    assert ledger.proposal(proposal.proposal_id).status \
        is ProposalStatus.PROPOSED

    standalone = ledger.proposal(proposal.proposal_id)

    def mutating_fn(received):
        received.status = ProposalStatus.APPLIED
        return ((1, 1), (2, 0))

    evaluation = evaluate_proposal(
        standalone, mutating_fn,
        regression_set_id="invented-regression")
    assert evaluation.after_pass == 2
    assert standalone.status is ProposalStatus.EVALUATED


def test_propose_cue_addition_validation():
    ledger, failure, _proposal = _ledger_with_proposal()
    with pytest.raises(ValueError):
        ledger.propose_cue_addition(
            [failure.failure_id], "によると")  # already present
    with pytest.raises(ValueError):
        ledger.propose_cue_addition(
            [failure.failure_id], "新しい手がかり",
            table="NO_SUCH_TABLE")
    with pytest.raises(KeyError):
        ledger.propose_cue_addition(["failure:99"], "新しい手がかり")


def test_ledger_checkpoint_round_trip_exact():
    ledger, _failure, proposal = _ledger_with_proposal()
    ledger.evaluate(proposal.proposal_id, _improving,
                    regression_set_id="invented-regression")
    ledger.evaluate(proposal.proposal_id, _improving,
                    regression_set_id="invented-regression")
    ledger.approve(proposal.proposal_id, "approver")
    ledger.apply(proposal.proposal_id, "human", "commit-example")
    checkpoint = ledger.checkpoint()
    restored = ProposalLedger.restore(
        json.loads(json.dumps(checkpoint, ensure_ascii=False)))
    assert restored.checkpoint() == checkpoint
    restored_json = ProposalLedger.restore_json(
        ledger.checkpoint_json())
    assert restored_json.checkpoint() == checkpoint
    # Restored ledger keeps working append-only.
    restored.rollback(proposal.proposal_id, "human", "revert")
    assert restored.proposal(proposal.proposal_id).status \
        is ProposalStatus.ROLLED_BACK


def test_ledger_restore_rejects_crafted_status():
    ledger, _failure, proposal = _ledger_with_proposal()
    checkpoint = copy.deepcopy(ledger.checkpoint())
    # Claim APPLIED without evaluation/approval/events.
    checkpoint["proposals"][0]["status"] = "APPLIED"
    checkpoint["proposals"][0]["approver"] = "forger"
    checkpoint["proposals"][0]["applied_by"] = "forger"
    checkpoint["proposals"][0]["version_tag"] = "fake"
    with pytest.raises(ValueError):
        ProposalLedger.restore(checkpoint)

    checkpoint = copy.deepcopy(ledger.checkpoint())
    checkpoint["proposals"][0]["failure_ids"] = ["failure:99"]
    with pytest.raises(ValueError):
        ProposalLedger.restore(checkpoint)

    checkpoint = copy.deepcopy(ledger.checkpoint())
    checkpoint["unknown"] = True
    with pytest.raises(ValueError):
        ProposalLedger.restore(checkpoint)


# -- layer 9: planning ---------------------------------------------------------


def _planner():
    planner = Planner()
    planner.new_task("a", "First", priority=1)
    planner.new_task("b", "Second", dependencies=["a"],
                     priority=5)
    planner.new_task("c", "Independent", priority=3)
    return planner


def test_task_dependencies_and_priority_order():
    planner = _planner()
    assert planner.task("b").state is TaskState.PENDING
    # Larger priority first among READY tasks.
    assert [t.id for t in planner.ready_tasks()] == ["c", "a"]
    with pytest.raises(PlanError):
        planner.start("b")  # dependency not DONE
    planner.start("a")
    assert planner.task("a").state is TaskState.RUNNING
    assert planner.task("a").attempts == 1
    planner.complete("a", result="done-a")
    assert planner.task("b").state is TaskState.READY
    assert [t.id for t in planner.ready_tasks()] == ["b", "c"]
    progress = planner.progress()
    assert progress["done"] == 1
    assert progress["total"] == 3
    assert progress["complete"] is False


def test_add_task_validation_and_cycle_detection():
    planner = Planner()
    planner.new_task("a", "First")
    with pytest.raises(PlanError):
        planner.new_task("a", "Duplicate id")
    with pytest.raises(PlanError):
        planner.new_task("b", "Unknown dep", dependencies=["nope"])
    with pytest.raises(PlanError):
        planner.new_task("self", "Self dep", dependencies=["self"])
    # Cycle within a batch is detected and the batch is atomic.
    with pytest.raises(PlanError):
        planner.add_tasks([
            Task(id="x", title="X", dependencies=("y",)),
            Task(id="y", title="Y", dependencies=("x",)),
        ])
    assert [t.id for t in planner.tasks] == ["a"]
    # Intra-batch dependencies without a cycle are fine.
    planner.add_tasks([
        Task(id="y", title="Y", dependencies=("x",)),
        Task(id="x", title="X"),
    ])
    assert planner.task("x").state is TaskState.READY
    assert planner.task("y").state is TaskState.PENDING


def test_retry_until_max_then_failed_terminal():
    planner = Planner()
    planner.new_task("flaky", "Flaky", max_retries=1)
    planner.new_task("after", "After", dependencies=["flaky"])
    planner.start("flaky")
    retried = planner.fail("flaky", "first failure")
    assert retried.state is TaskState.READY
    assert retried.error == "first failure"
    planner.start("flaky")
    failed = planner.fail("flaky", "second failure")
    assert failed.state is TaskState.FAILED
    assert failed.attempts == 2  # first attempt + one retry
    with pytest.raises(PlanError):
        planner.start("flaky")
    # Dependent stays PENDING and is reported blocked.
    assert planner.task("after").state is TaskState.PENDING
    assert planner.progress()["blocked_ids"] == ["after"]


def test_no_retries_means_one_attempt():
    planner = Planner()
    planner.new_task("once", "Once")
    planner.start("once")
    assert planner.fail("once", "nope").state is TaskState.FAILED


def test_suspend_resume_whole_plan():
    planner = _planner()
    planner.start("a")
    planner.suspend()
    assert planner.suspended is True
    assert planner.ready_tasks() == []
    assert planner.task("a").state is TaskState.SUSPENDED
    assert planner.task("a").suspended_from is TaskState.RUNNING
    with pytest.raises(PlanError):
        planner.start("c")
    with pytest.raises(PlanError):
        planner.suspend()
    # Tasks added while suspended enter suspended.
    planner.new_task("d", "Added while suspended")
    assert planner.task("d").state is TaskState.SUSPENDED
    planner.resume()
    assert planner.suspended is False
    assert planner.task("a").state is TaskState.RUNNING
    assert planner.task("b").state is TaskState.PENDING
    assert planner.task("d").state is TaskState.READY
    planner.complete("a")
    assert planner.task("b").state is TaskState.READY


def test_suspend_resume_single_task():
    planner = _planner()
    planner.suspend_task("c")
    assert [t.id for t in planner.ready_tasks()] == ["a"]
    planner.resume_task("c")
    assert planner.task("c").state is TaskState.READY


def test_planner_checkpoint_round_trip_exact():
    planner = _planner()
    planner.start("a")
    planner.complete("a", result="done-a")
    planner.start("b")
    planner.suspend()
    checkpoint = planner.checkpoint()
    restored = Planner.restore(
        json.loads(json.dumps(checkpoint, ensure_ascii=False)))
    assert restored.checkpoint() == checkpoint
    assert Planner.restore_json(
        planner.checkpoint_json()).checkpoint() == checkpoint
    restored.resume()
    assert restored.task("b").state is TaskState.RUNNING
    restored.complete("b")
    assert restored.task("b").state is TaskState.DONE


def test_planner_restore_rejects_inconsistent_state():
    planner = _planner()
    checkpoint = copy.deepcopy(planner.checkpoint())
    # b is READY while its dependency a is not DONE.
    for task in checkpoint["tasks"]:
        if task["id"] == "b":
            task["state"] = "READY"
    with pytest.raises(ValueError):
        Planner.restore(checkpoint)

    checkpoint = copy.deepcopy(planner.checkpoint())
    checkpoint["tasks"][0]["dependencies"] = ["ghost"]
    with pytest.raises(ValueError):
        Planner.restore(checkpoint)

    checkpoint = copy.deepcopy(planner.checkpoint())
    checkpoint["tasks"][1]["sequence"] = 99
    with pytest.raises(ValueError):
        Planner.restore(checkpoint)


def test_returned_tasks_are_copies():
    planner = _planner()
    leaked = planner.task("a")
    leaked.state = TaskState.DONE
    assert planner.task("a").state is TaskState.READY
    assert planner.task("b").state is TaskState.PENDING


# -- layer 9: verdict -> investigation tasks -----------------------------------


def test_verdict_insufficient_evidence_generates_tasks():
    verdict = {
        "hypothesis_text": "扉は開いた。",
        "status": "INSUFFICIENT_EVIDENCE",
        "supporting_evidence_ids": ["ev:a"],
        "counterevidence_ids": [],
        "held_evidence_ids": ["ev:held"],
        "unverified_support_ids": ["ev:unverified"],
        "accepted": False,
    }
    tasks = tasks_from_verdict(verdict, id_prefix="inv")
    kinds = [t.kind for t in tasks]
    assert "seek_independent_source" in kinds
    assert "verify_provenance" in kinds
    assert "resolve_held_claims" in kinds
    assert kinds[-1] == "reverify_hypothesis"
    reverify = tasks[-1]
    assert set(reverify.dependencies) == {
        t.id for t in tasks[:-1]}
    seek = next(t for t in tasks
                if t.kind == "seek_independent_source")
    assert seek.checker_name == "verify_independent_support"
    assert seek.evidence_ids == ("ev:a",)
    # Data only: nothing has run.
    assert all(t.attempts == 0 for t in tasks)

    planner = Planner()
    planner.add_investigation_tasks(verdict, id_prefix="inv")
    ready_kinds = {t.kind for t in planner.ready_tasks()}
    assert "seek_independent_source" in ready_kinds
    assert planner.task("inv-reverify").state is TaskState.PENDING


def test_verdict_contradiction_generates_resolution_task():
    verdict = {
        "hypothesis_text": "扉は開いた。",
        "status": "CONTRADICTS",
        "supporting_evidence_ids": ["ev:a"],
        "counterevidence_ids": ["ev:b"],
        "accepted": False,
    }
    tasks = tasks_from_verdict(verdict, id_prefix="inv")
    resolve = tasks[0]
    assert resolve.kind == "resolve_contradiction"
    assert set(resolve.evidence_ids) == {"ev:a", "ev:b"}
    assert tasks[-1].kind == "reverify_hypothesis"
    assert resolve.id in tasks[-1].dependencies


def test_verdict_accepted_supports_generates_nothing():
    verdict = {
        "hypothesis_text": "扉は開いた。",
        "status": "SUPPORTS",
        "supporting_evidence_ids": ["ev:a", "ev:b"],
        "counterevidence_ids": [],
        "accepted": True,
    }
    assert tasks_from_verdict(verdict) == []
    # SUPPORTS but not accepted (independence shortfall) still
    # generates a seek-independent-source task.
    verdict["accepted"] = False
    kinds = [t.kind for t in tasks_from_verdict(verdict)]
    assert "seek_independent_source" in kinds


def test_verdict_unknown_status_rejected():
    with pytest.raises(ValueError):
        tasks_from_verdict({"status": "MAYBE"})


def test_tasks_from_contradiction():
    tasks = tasks_from_contradiction(
        {"subject": "扉", "content": "開いた",
         "positive_evidence_ids": ["ev:a"],
         "negative_evidence_ids": ["ev:b"],
         "status": "AMBIGUOUS_HELD", "resolved": False},
        id_prefix="contra")
    assert [t.kind for t in tasks] == [
        "resolve_contradiction", "recheck_contradictions"]
    assert tasks[1].dependencies == (tasks[0].id,)
    planner = Planner()
    planner.add_tasks(tasks)
    assert [t.id for t in planner.ready_tasks()] == ["contra-resolve"]

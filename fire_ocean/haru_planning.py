"""HARU planning layer (layer 9): task plans as data, no executor.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  This layer holds a plan: tasks with
dependencies, priorities, completion criteria, and a state
machine.  It does **not execute anything**: starting/completing
a task records state transitions made by a caller (human or
another layer), and investigation tasks generated from a
hypothesis verdict are data for a caller to act on.  There is
no scheduler, no worker, and no side effect beyond plan state.

State machine per task:

- ``PENDING``: dependencies not all DONE yet.
- ``READY``: dependencies DONE, not started.  ``ready_tasks()``
  returns these in priority order (larger ``priority`` first,
  ties broken by insertion sequence).
- ``RUNNING``: started; ``attempts`` counts starts.
- ``DONE``: completed (terminal).
- ``FAILED``: failed after exhausting retries (terminal).
  ``max_retries`` is the number of *retries* after the first
  attempt, so a task runs at most ``max_retries + 1`` times;
  a failure with retries left returns the task to READY with
  the error recorded.
- ``SUSPENDED``: held by ``suspend()`` (whole plan) or
  ``suspend_task()``; the pre-suspend state is remembered and
  restored on resume (readiness is then recomputed).

Dependencies: ``add_task`` requires dependencies to already be
in the plan; ``add_tasks`` adds a batch atomically and allows
dependencies within the batch.  Both reject duplicate ids,
self-dependencies, duplicate dependencies, and dependency
cycles.  A task whose dependency FAILED terminally stays
PENDING and is reported as blocked in ``progress()``; the
planner never silently drops or reroutes it.

Investigation generation: ``tasks_from_verdict`` turns a
hypothesis verdict-like dict (``haru_reason.HypothesisVerdict``
``to_dict()`` shape) into follow-up tasks -- seek an
independent source, verify unverified provenance, resolve a
contradiction, resolve held claims, identify an unidentified
subject, review out-of-model scope -- ending in a re-verify
task that depends on the generated investigations.  An
accepted SUPPORTS verdict generates no tasks.  Generation is
pure data: nothing is fetched, checked, or executed.

``checkpoint`` / ``restore`` round-trip exactly through JSON.
Restore is strict: unknown keys, wrong types, duplicate ids,
non-contiguous sequences, unknown/cyclic dependencies, and
state/attempt inconsistencies (e.g. READY with an unfinished
dependency, FAILED with retries left, DONE never attempted)
are refused.  A checkpoint has no authenticity or signature.
``result``/``error`` are strings (or None) so checkpoints stay
exact JSON; richer results belong to the caller.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Optional

__all__ = [
    "PlanError",
    "Planner",
    "Task",
    "TaskState",
    "tasks_from_contradiction",
    "tasks_from_verdict",
]


class PlanError(ValueError):
    """An invalid plan operation or state transition."""


class TaskState(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    SUSPENDED = "SUSPENDED"


_TERMINAL = (TaskState.DONE, TaskState.FAILED)
_SUSPENDABLE = (TaskState.PENDING, TaskState.READY,
                TaskState.RUNNING)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _require_str(value: Any, field_name: str,
                 allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty
                                      and not value.strip()):
        raise ValueError(
            f"{field_name} must be a "
            f"{'' if allow_empty else 'non-empty '}string")
    return value


def _require_str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(
            value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of strings")
    out = tuple(value)
    for item in out:
        _require_str(item, field_name)
    if len(set(out)) != len(out):
        raise ValueError(f"{field_name} must not contain duplicates")
    return out


def _exact_keys(data: Any, allowed: set[str], what: str) -> dict:
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object")
    unknown = set(data) - allowed
    missing = allowed - set(data)
    if unknown or missing:
        raise ValueError(
            f"{what}: unknown keys {sorted(unknown)}, "
            f"missing keys {sorted(missing)}")
    return data


@dataclass
class Task:
    """One planned task.  ``sequence`` is insertion order."""

    id: str
    title: str
    sequence: int = 0
    dependencies: tuple[str, ...] = ()
    priority: int = 0
    state: TaskState = TaskState.PENDING
    completion_criteria: str = ""
    checker_name: Optional[str] = None
    attempts: int = 0
    max_retries: int = 0
    result: Optional[str] = None
    error: Optional[str] = None
    kind: str = "manual"
    detail: str = ""
    evidence_ids: tuple[str, ...] = ()
    suspended_from: Optional[TaskState] = None

    def __post_init__(self) -> None:
        _require_str(self.id, "task id")
        _require_str(self.title, "task title")
        if not _is_int(self.sequence) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative int")
        self.dependencies = _require_str_tuple(
            self.dependencies, "dependencies")
        if self.id in self.dependencies:
            raise PlanError(
                f"task {self.id!r} depends on itself (cycle)")
        if not _is_int(self.priority):
            raise ValueError("priority must be an int")
        if not isinstance(self.state, TaskState):
            try:
                self.state = TaskState(self.state)
            except (ValueError, TypeError):
                raise ValueError(
                    f"state must be one of "
                    f"{[s.value for s in TaskState]}") from None
        _require_str(self.completion_criteria,
                     "completion_criteria", allow_empty=True)
        if self.checker_name is not None:
            _require_str(self.checker_name, "checker_name")
        if not _is_int(self.attempts) or self.attempts < 0:
            raise ValueError("attempts must be a non-negative int")
        if not _is_int(self.max_retries) or self.max_retries < 0:
            raise ValueError(
                "max_retries must be a non-negative int")
        if self.attempts > self.max_retries + 1:
            raise ValueError(
                "attempts exceeds max_retries + 1")
        for name in ("result", "error"):
            value = getattr(self, name)
            if value is not None:
                _require_str(value, name, allow_empty=True)
        _require_str(self.kind, "kind")
        _require_str(self.detail, "detail", allow_empty=True)
        self.evidence_ids = _require_str_tuple(
            self.evidence_ids, "evidence_ids")
        if self.suspended_from is not None and not isinstance(
                self.suspended_from, TaskState):
            try:
                self.suspended_from = TaskState(self.suspended_from)
            except (ValueError, TypeError):
                raise ValueError(
                    "suspended_from must be a task state") from None
        self._validate_state_fields()

    def _validate_state_fields(self) -> None:
        if self.state is TaskState.SUSPENDED:
            if self.suspended_from not in _SUSPENDABLE:
                raise ValueError(
                    "SUSPENDED task must remember a "
                    "PENDING/READY/RUNNING suspended_from")
        elif self.suspended_from is not None:
            raise ValueError(
                "non-SUSPENDED task cannot carry suspended_from")
        if self.state in (TaskState.RUNNING, TaskState.DONE) \
                and self.attempts < 1:
            raise ValueError(
                f"{self.state.value} task was never attempted")
        if self.state is TaskState.FAILED and \
                self.attempts <= self.max_retries:
            raise ValueError(
                "FAILED task still has retries left; it should "
                "be READY")
        if self.state in (TaskState.PENDING, TaskState.READY) \
                and self.attempts > self.max_retries:
            raise ValueError(
                f"{self.state.value} task has exhausted retries; "
                "it should be FAILED")

    @property
    def is_terminal(self) -> bool:
        return self.state in _TERMINAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "sequence": self.sequence,
            "dependencies": list(self.dependencies),
            "priority": self.priority,
            "state": self.state.value,
            "completion_criteria": self.completion_criteria,
            "checker_name": self.checker_name,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "result": self.result,
            "error": self.error,
            "kind": self.kind,
            "detail": self.detail,
            "evidence_ids": list(self.evidence_ids),
            "suspended_from": (self.suspended_from.value
                               if self.suspended_from else None),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Task":
        _exact_keys(data, {
            "id", "title", "sequence", "dependencies", "priority",
            "state", "completion_criteria", "checker_name",
            "attempts", "max_retries", "result", "error", "kind",
            "detail", "evidence_ids", "suspended_from"}, "task")
        return cls(
            id=data["id"], title=data["title"],
            sequence=data["sequence"],
            dependencies=data["dependencies"],
            priority=data["priority"], state=data["state"],
            completion_criteria=data["completion_criteria"],
            checker_name=data["checker_name"],
            attempts=data["attempts"],
            max_retries=data["max_retries"], result=data["result"],
            error=data["error"], kind=data["kind"],
            detail=data["detail"],
            evidence_ids=data["evidence_ids"],
            suspended_from=data["suspended_from"])


def _find_cycle(tasks: Iterable[Task]) -> Optional[list[str]]:
    """One dependency cycle as a path, or None if acyclic."""
    deps = {t.id: t.dependencies for t in tasks}
    visiting: list[str] = []
    done: set[str] = set()

    def visit(node: str) -> Optional[list[str]]:
        if node in done:
            return None
        if node in visiting:
            return visiting[visiting.index(node):] + [node]
        visiting.append(node)
        for dep in deps.get(node, ()):
            if dep in deps:
                cycle = visit(dep)
                if cycle:
                    return cycle
        visiting.pop()
        done.add(node)
        return None

    for task_id in deps:
        cycle = visit(task_id)
        if cycle:
            return cycle
    return None


class Planner:
    """A dependency-ordered task plan; records, never executes."""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._suspended = False

    # -- accessors -----------------------------------------------------------

    @property
    def suspended(self) -> bool:
        return self._suspended

    @property
    def tasks(self) -> tuple[Task, ...]:
        return tuple(copy.deepcopy(t) for t in self._ordered())

    def task(self, task_id: str) -> Task:
        return copy.deepcopy(self._ref(task_id))

    def _ref(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise KeyError(f"unknown task {task_id!r}") from None

    def _ordered(self) -> list[Task]:
        return sorted(self._tasks.values(),
                      key=lambda t: t.sequence)

    # -- adding --------------------------------------------------------------

    def _prepare(self, task: Task, sequence: int) -> Task:
        """A fresh copy of ``task`` ready to enter the plan."""
        prepared = copy.deepcopy(task)
        prepared.sequence = sequence
        # New tasks always enter unattempted; readiness is
        # derived from dependencies (or suspension) below.
        prepared.state = TaskState.PENDING
        prepared.attempts = 0
        prepared.result = None
        prepared.error = None
        prepared.suspended_from = None
        return prepared

    def _refresh_readiness(self) -> None:
        for task in self._tasks.values():
            if task.state in (TaskState.PENDING, TaskState.READY):
                deps_done = all(
                    self._tasks[dep].state is TaskState.DONE
                    for dep in task.dependencies)
                task.state = (TaskState.READY if deps_done
                              else TaskState.PENDING)

    def add_task(self, task: Task) -> Task:
        """Add one task; dependencies must already be in the plan."""
        return self.add_tasks([task])[0]

    def add_tasks(self, tasks: Iterable[Task]) -> list[Task]:
        """Add a batch atomically; intra-batch dependencies allowed.

        Rejects duplicate ids (against the plan or within the
        batch), unknown dependencies, and dependency cycles.
        On any rejection the plan is unchanged.
        """
        batch = list(tasks)
        for task in batch:
            if not isinstance(task, Task):
                raise ValueError("tasks must be Task instances")
        batch_ids = [t.id for t in batch]
        if len(set(batch_ids)) != len(batch_ids):
            raise PlanError("duplicate task id within batch")
        for task_id in batch_ids:
            if task_id in self._tasks:
                raise PlanError(
                    f"task id {task_id!r} already in plan")
        known = set(self._tasks) | set(batch_ids)
        for task in batch:
            unknown = [d for d in task.dependencies
                       if d not in known]
            if unknown:
                raise PlanError(
                    f"task {task.id!r} depends on unknown "
                    f"task(s) {unknown}")
        prepared = [self._prepare(t, len(self._tasks) + i)
                    for i, t in enumerate(batch)]
        cycle = _find_cycle(
            list(self._tasks.values()) + prepared)
        if cycle:
            raise PlanError(
                "dependency cycle: " + " -> ".join(cycle))
        for task in prepared:
            self._tasks[task.id] = task
        self._refresh_readiness()
        if self._suspended:
            for task in prepared:
                task.suspended_from = task.state
                task.state = TaskState.SUSPENDED
        return [copy.deepcopy(t) for t in prepared]

    def new_task(self, task_id: str, title: str,
                 dependencies: Iterable[str] = (),
                 priority: int = 0,
                 completion_criteria: str = "",
                 checker_name: Optional[str] = None,
                 max_retries: int = 0, kind: str = "manual",
                 detail: str = "",
                 evidence_ids: Iterable[str] = ()) -> Task:
        """Convenience constructor + ``add_task``."""
        return self.add_task(Task(
            id=task_id, title=title,
            dependencies=tuple(dependencies), priority=priority,
            completion_criteria=completion_criteria,
            checker_name=checker_name, max_retries=max_retries,
            kind=kind, detail=detail,
            evidence_ids=tuple(evidence_ids)))

    # -- scheduling views ------------------------------------------------------

    def ready_tasks(self) -> list[Task]:
        """READY tasks, larger priority first, then insertion."""
        if self._suspended:
            return []
        ready = [t for t in self._tasks.values()
                 if t.state is TaskState.READY]
        ready.sort(key=lambda t: (-t.priority, t.sequence))
        return [copy.deepcopy(t) for t in ready]

    def blocked_tasks(self) -> list[Task]:
        """PENDING tasks with a terminally FAILED dependency."""
        blocked = [
            t for t in self._ordered()
            if t.state is TaskState.PENDING and any(
                self._tasks[d].state is TaskState.FAILED
                for d in t.dependencies)]
        return [copy.deepcopy(t) for t in blocked]

    def progress(self) -> dict[str, Any]:
        counts = {state.value: 0 for state in TaskState}
        for task in self._tasks.values():
            counts[task.state.value] += 1
        total = len(self._tasks)
        return {
            "total": total,
            "counts": counts,
            "done": counts[TaskState.DONE.value],
            "failed": counts[TaskState.FAILED.value],
            "done_fraction": (counts[TaskState.DONE.value] / total
                              if total else 0.0),
            "ready_ids": [t.id for t in self.ready_tasks()],
            "running_ids": [t.id for t in self._ordered()
                            if t.state is TaskState.RUNNING],
            "blocked_ids": [t.id for t in self.blocked_tasks()],
            "suspended": self._suspended,
            "complete": total > 0 and all(
                t.state is TaskState.DONE
                for t in self._tasks.values()),
        }

    # -- state transitions -----------------------------------------------------

    def start(self, task_id: str) -> Task:
        if self._suspended:
            raise PlanError("plan is suspended; resume it first")
        task = self._ref(task_id)
        if task.state is not TaskState.READY:
            raise PlanError(
                f"cannot start a {task.state.value} task; "
                "only READY tasks start")
        task.attempts += 1
        task.state = TaskState.RUNNING
        task.error = None
        return copy.deepcopy(task)

    def complete(self, task_id: str,
                 result: Optional[str] = None) -> Task:
        task = self._ref(task_id)
        if task.state is not TaskState.RUNNING:
            raise PlanError(
                f"cannot complete a {task.state.value} task; "
                "only RUNNING tasks complete")
        if result is not None:
            _require_str(result, "result", allow_empty=True)
        task.state = TaskState.DONE
        task.result = result
        task.error = None
        self._refresh_readiness()
        return copy.deepcopy(task)

    def fail(self, task_id: str, error: str) -> Task:
        """Record a failed attempt; retry or terminal FAILED.

        With retries left (``attempts <= max_retries``) the task
        returns to READY; otherwise it is FAILED terminally and
        its dependents stay PENDING (reported blocked).
        """
        _require_str(error, "error")
        task = self._ref(task_id)
        if task.state is not TaskState.RUNNING:
            raise PlanError(
                f"cannot fail a {task.state.value} task; "
                "only RUNNING tasks fail")
        task.error = error
        if task.attempts <= task.max_retries:
            task.state = TaskState.READY
        else:
            task.state = TaskState.FAILED
        return copy.deepcopy(task)

    def suspend_task(self, task_id: str) -> Task:
        task = self._ref(task_id)
        if task.state not in _SUSPENDABLE:
            raise PlanError(
                f"cannot suspend a {task.state.value} task")
        task.suspended_from = task.state
        task.state = TaskState.SUSPENDED
        return copy.deepcopy(task)

    def resume_task(self, task_id: str) -> Task:
        if self._suspended:
            raise PlanError(
                "plan is suspended; resume the whole plan")
        task = self._ref(task_id)
        if task.state is not TaskState.SUSPENDED:
            raise PlanError(
                f"cannot resume a {task.state.value} task")
        task.state = task.suspended_from or TaskState.PENDING
        task.suspended_from = None
        self._refresh_readiness()
        return copy.deepcopy(task)

    def suspend(self) -> None:
        """Suspend the whole plan (terminal tasks unchanged)."""
        if self._suspended:
            raise PlanError("plan is already suspended")
        self._suspended = True
        for task in self._tasks.values():
            if task.state in _SUSPENDABLE:
                task.suspended_from = task.state
                task.state = TaskState.SUSPENDED

    def resume(self) -> None:
        """Resume the whole plan, restoring pre-suspend states."""
        if not self._suspended:
            raise PlanError("plan is not suspended")
        self._suspended = False
        for task in self._tasks.values():
            if task.state is TaskState.SUSPENDED:
                task.state = task.suspended_from or TaskState.PENDING
                task.suspended_from = None
        self._refresh_readiness()

    # -- investigation generation --------------------------------------------

    def add_investigation_tasks(
            self, verdict: dict[str, Any],
            id_prefix: str = "investigation") -> list[Task]:
        """Generate follow-up tasks from a verdict and add them.

        Data only: the tasks enter the plan unexecuted.  Raises
        on id collision; choose a distinct ``id_prefix`` per
        verdict investigated in the same plan.
        """
        return self.add_tasks(
            tasks_from_verdict(verdict, id_prefix=id_prefix))

    # -- checkpoint / restore --------------------------------------------------

    def checkpoint(self) -> dict[str, Any]:
        """JSON-serializable exact snapshot of the plan."""
        return {
            "format": "haru-planning-v1",
            "suspended": self._suspended,
            "tasks": [t.to_dict() for t in self._ordered()],
        }

    def checkpoint_json(self) -> str:
        return json.dumps(self.checkpoint(), ensure_ascii=False,
                          sort_keys=True)

    @classmethod
    def restore(cls, checkpoint: dict[str, Any]) -> "Planner":
        """Restore a checkpoint, validating integrity strictly."""
        _exact_keys(checkpoint, {"format", "suspended", "tasks"},
                    "planning checkpoint")
        if checkpoint["format"] != "haru-planning-v1":
            raise ValueError("unknown planning checkpoint format")
        if type(checkpoint["suspended"]) is not bool:
            raise ValueError("suspended must be a bool")
        if not isinstance(checkpoint["tasks"], list):
            raise ValueError("checkpoint tasks must be a list")
        tasks = [Task.from_dict(t) for t in checkpoint["tasks"]]
        ids = [t.id for t in tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate task ids in checkpoint")
        for index, task in enumerate(tasks):
            if task.sequence != index:
                raise ValueError(
                    "task sequences must be contiguous from 0 "
                    "in checkpoint order")
        known = set(ids)
        for task in tasks:
            unknown = [d for d in task.dependencies
                       if d not in known]
            if unknown:
                raise ValueError(
                    f"task {task.id!r} depends on unknown "
                    f"task(s) {unknown}")
        cycle = _find_cycle(tasks)
        if cycle:
            raise ValueError(
                "dependency cycle: " + " -> ".join(cycle))
        by_id = {t.id: t for t in tasks}
        suspended = checkpoint["suspended"]
        for task in tasks:
            deps_done = all(
                by_id[d].state is TaskState.DONE
                for d in task.dependencies)
            effective = (task.suspended_from
                         if task.state is TaskState.SUSPENDED
                         else task.state)
            if effective is TaskState.READY and not deps_done:
                raise ValueError(
                    f"task {task.id!r} is READY but a dependency "
                    "is not DONE")
            if effective is TaskState.PENDING and deps_done:
                raise ValueError(
                    f"task {task.id!r} is PENDING but all "
                    "dependencies are DONE (should be READY)")
            if effective is TaskState.RUNNING and not deps_done:
                raise ValueError(
                    f"task {task.id!r} is RUNNING but a dependency "
                    "is not DONE")
            if suspended and task.state in _SUSPENDABLE:
                raise ValueError(
                    "plan is suspended but task "
                    f"{task.id!r} is {task.state.value}")
        planner = cls()
        planner._tasks = by_id
        planner._suspended = suspended
        return planner

    @classmethod
    def restore_json(cls, text: str) -> "Planner":
        return cls.restore(json.loads(text))


# ---------------------------------------------------------------------------
# Investigation task generation (data only)
# ---------------------------------------------------------------------------

def _verdict_ids(verdict: dict[str, Any], key: str) -> tuple[str, ...]:
    value = verdict.get(key) or ()
    return _require_str_tuple(tuple(value), key)


def tasks_from_verdict(verdict: dict[str, Any],
                       id_prefix: str = "investigation"
                       ) -> list[Task]:
    """Follow-up investigation tasks for a verdict-like dict.

    Accepts the ``HypothesisVerdict.to_dict()`` shape.  Returns
    unexecuted tasks (sequences are placeholders; a ``Planner``
    assigns real sequences on ``add_tasks``).  An accepted
    SUPPORTS verdict needs no investigation and returns ``[]``.
    """
    if not isinstance(verdict, dict):
        raise ValueError("verdict must be a dict")
    _require_str(id_prefix, "id_prefix")
    status = verdict.get("status")
    _require_str(status, "verdict status")
    hypothesis = verdict.get("hypothesis_text") or ""
    _require_str(hypothesis, "hypothesis_text", allow_empty=True)
    accepted = verdict.get("accepted") is True
    counter = _verdict_ids(verdict, "counterevidence_ids")
    supporting = _verdict_ids(verdict, "supporting_evidence_ids")
    held = _verdict_ids(verdict, "held_evidence_ids")
    unverified = _verdict_ids(verdict, "unverified_support_ids")
    contradictions = verdict.get("contradictions") or []
    if not isinstance(contradictions, list):
        raise ValueError("verdict contradictions must be a list")

    generated: list[Task] = []

    def add(suffix: str, title: str, kind: str, criteria: str,
            checker: Optional[str], priority: int,
            evidence_ids: tuple[str, ...] = (),
            dependencies: tuple[str, ...] = ()) -> None:
        generated.append(Task(
            id=f"{id_prefix}-{suffix}", title=title,
            sequence=len(generated), dependencies=dependencies,
            priority=priority, completion_criteria=criteria,
            checker_name=checker, kind=kind, detail=hypothesis,
            evidence_ids=evidence_ids))

    has_contradiction = bool(counter) or bool(contradictions) \
        or status == "CONTRADICTS"
    if status == "SUPPORTS" and accepted and not has_contradiction:
        return []
    if status not in ("SUPPORTS", "CONTRADICTS",
                      "INSUFFICIENT_EVIDENCE", "UNIDENTIFIED",
                      "OUT_OF_MODEL"):
        raise ValueError(f"unknown verdict status {status!r}")

    if has_contradiction:
        evidence = tuple(dict.fromkeys(counter + supporting))
        add("resolve-contradiction",
            "Resolve contradiction for hypothesis",
            "resolve_contradiction",
            "counterevidence and supporting evidence are "
            "separated by time/context or one side is corrected; "
            "the contradiction is not merely outvoted",
            "verify_no_counterevidence", priority=30,
            evidence_ids=evidence)
    if status == "INSUFFICIENT_EVIDENCE" or (
            status == "SUPPORTS" and not accepted):
        add("seek-independent-source",
            "Seek an independent source for hypothesis",
            "seek_independent_source",
            "at least two independent verified dependency roots "
            "support the hypothesis (same-source or derived "
            "republication counts once)",
            "verify_independent_support", priority=20,
            evidence_ids=supporting)
    if unverified:
        add("verify-provenance",
            "Verify provenance of unverified supporting evidence",
            "verify_provenance",
            "each unverified support has a declared source and "
            "derivation, or is excluded from independence counts",
            "verify_provenance_declared", priority=20,
            evidence_ids=unverified)
    if held:
        add("resolve-held",
            "Resolve held claims bearing on hypothesis",
            "resolve_held_claims",
            "held (reported/conditional/uncertain) evidence is "
            "either grounded as asserted evidence or explicitly "
            "excluded; it is never upgraded silently",
            "verify_held_resolved", priority=10,
            evidence_ids=held)
    if status == "UNIDENTIFIED":
        add("identify-subject",
            "Identify the unidentified subject/reference",
            "identify_subject",
            "the subject/reference is identified from evidence, "
            "not guessed from a single visible candidate",
            "verify_subject_identified", priority=20)
    if status == "OUT_OF_MODEL":
        add("review-scope",
            "Review model scope for out-of-model hypothesis",
            "review_model_scope",
            "a human decides whether the hypothesis is inside "
            "HARU's model scope; no verdict is forced",
            None, priority=10)
    if generated:
        add("reverify", "Re-verify hypothesis after investigation",
            "reverify_hypothesis",
            "the hypothesis is re-verified against the updated "
            "evidence and the new verdict is recorded",
            "verify_hypothesis", priority=0,
            dependencies=tuple(t.id for t in generated))
    return generated


def tasks_from_contradiction(contradiction: dict[str, Any],
                             id_prefix: str = "contradiction"
                             ) -> list[Task]:
    """Investigation tasks for one contradiction dict (data only)."""
    if not isinstance(contradiction, dict):
        raise ValueError("contradiction must be a dict")
    _require_str(id_prefix, "id_prefix")
    positive = _verdict_ids(contradiction, "positive_evidence_ids")
    negative = _verdict_ids(contradiction, "negative_evidence_ids")
    subject = contradiction.get("subject")
    content = contradiction.get("content")
    detail = f"subject={subject!r} content={content!r}"
    resolve = Task(
        id=f"{id_prefix}-resolve",
        title="Resolve held contradiction",
        sequence=0, priority=30,
        completion_criteria=(
            "positive and negative evidence are separated by "
            "time/context or one side is corrected; the "
            "contradiction stays held ambiguous until then"),
        checker_name="verify_no_counterevidence",
        kind="resolve_contradiction", detail=detail,
        evidence_ids=tuple(dict.fromkeys(positive + negative)))
    recheck = Task(
        id=f"{id_prefix}-recheck",
        title="Recheck contradictions after resolution",
        sequence=1, dependencies=(resolve.id,), priority=0,
        completion_criteria=(
            "contradiction detection over the live view no "
            "longer reports this subject/content pair"),
        checker_name="verify_no_contradiction",
        kind="recheck_contradictions", detail=detail)
    return [resolve, recheck]

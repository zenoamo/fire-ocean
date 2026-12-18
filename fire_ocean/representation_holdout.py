"""Train a declared hypothesis on one slice and score it on another.

The slice that is scored is not an input to fitting or to
selection.  Selection uses the same key as expressibility:
highest training consistency, then fewer factors.  The
consistency bar is the existing 0.999 gate.  Merge size is
recorded and does not change a diagnostic label.  No rule is
written into ``discovered_rules``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import tracemalloc

from .graph import Triple
from .limit_diagnosis import TRAIN_CONSISTENCY
from .structure_search import Hypothesis, SearchConfig, score_hypotheses


MEASURED = "measured"
UNMEASURED = "unmeasured"
# Same key as ``_best_class_consistency``.  Not a new selector.
_SELECT = "train_score_then_fewer_factors"


@dataclass(frozen=True)
class QueryScore:
    """Predictions of one frozen hypothesis.  Abstention is not a match."""

    n: int
    matches: int
    answered: int

    @property
    def consistency(self) -> float | None:
        if self.n == 0:
            return None
        return self.matches / self.n

    @property
    def conditional(self) -> float | None:
        if self.answered == 0:
            return None
        return self.matches / self.answered

    @property
    def abstain(self) -> float | None:
        if self.n == 0:
            return None
        return (self.n - self.answered) / self.n


@dataclass(frozen=True)
class CandidateScore:
    family: str
    detail: str
    n_factors: int
    train_consistency: float
    train_predictive: float
    train_abstain: float
    heldout_consistency: float | None
    heldout_conditional: float | None
    heldout_abstain: float | None


@dataclass(frozen=True)
class HoldoutRow:
    status: str
    reason: str
    selected: CandidateScore | None
    merge: CandidateScore | None
    simpler: CandidateScore | None
    reference_family: str | None
    reference_detail: str | None
    hypothesis_changed: bool | None
    runtime_s: float | None
    tracemalloc_peak: int | None
    rss_bytes: int | None
    discovered_rules: tuple[str, ...] = ()
    alternatives: tuple[CandidateScore, ...] = field(default_factory=tuple)

    @property
    def reproduced(self) -> bool | None:
        """Hypothesis A.  Training consistency clears the existing bar."""
        if self.status != MEASURED or self.selected is None:
            return None
        return self.selected.train_consistency >= TRAIN_CONSISTENCY

    @property
    def generalized(self) -> bool | None:
        """Hypothesis B.  The same frozen hypothesis clears that bar on held-out triples.

        Abstention counts as a miss.  This does not say a structural
        rule was discovered.
        """
        if self.status != MEASURED or self.selected is None:
            return None
        score = self.selected.heldout_consistency
        if score is None:
            return None
        return score >= TRAIN_CONSISTENCY

    @property
    def gap(self) -> float | None:
        if self.selected is None or self.selected.heldout_consistency is None:
            return None
        return (self.selected.train_consistency
                - self.selected.heldout_consistency)


def selection_key(hyp: Hypothesis) -> tuple:
    return (hyp.train_score, -hyp.n_factors, hyp.family, hyp.detail)


def select_hypothesis(found: list[Hypothesis],
                      config: SearchConfig | None = None
                      ) -> Hypothesis | None:
    """Pick from training scores only.  Validation fields are ignored."""
    config = config or SearchConfig()
    allowed = [hyp for hyp in found
               if config.allows(hyp.family, hyp.n_factors)
               and hyp.family != "majority"]
    if not allowed:
        return None
    return max(allowed, key=selection_key)


def _simpler(candidates: list[CandidateScore]) -> CandidateScore | None:
    """Smallest factor count among those that clear the training bar.

    The bar is the existing training gate.  Held-out scores are
    not an input.
    """
    clearing = [item for item in candidates
                if item.train_consistency >= TRAIN_CONSISTENCY]
    if not clearing:
        return None
    return min(clearing, key=lambda item: (
        item.n_factors, item.family, item.detail))


def score_queries(predictor, triples: list[Triple]) -> QueryScore:
    matches = 0
    answered = 0
    for triple in triples:
        predicted = predictor(triple.subject, triple.relation)
        if predicted is None:
            continue
        answered += 1
        if predicted == triple.obj:
            matches += 1
    return QueryScore(n=len(triples), matches=matches, answered=answered)


def _candidate(hyp: Hypothesis, train: list[Triple],
               held: list[Triple]) -> CandidateScore:
    trained = score_queries(hyp.predict, train)
    held_score = score_queries(hyp.predict, held)
    return CandidateScore(
        family=hyp.family,
        detail=hyp.detail,
        n_factors=hyp.n_factors,
        train_consistency=float(hyp.train_score),
        train_predictive=trained.consistency if trained.n else 0.0,
        train_abstain=trained.abstain if trained.n else 0.0,
        heldout_consistency=held_score.consistency,
        heldout_conditional=held_score.conditional,
        heldout_abstain=held_score.abstain,
    )


def _rss_bytes() -> int | None:
    """Resident set size in bytes, or None where it cannot be read.

    Windows uses psapi; POSIX uses ``resource.getrusage`` (ru_maxrss
    is KiB on Linux, bytes on macOS).  Measurement must never break
    the fit, so every failure path returns None.
    """
    import sys
    if sys.platform != "win32":
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except (ImportError, OSError, ValueError):
            return None
        if peak <= 0:
            return None
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = kernel.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return None
    return int(counters.WorkingSetSize)


def fit_candidates(train: list[Triple], held: list[Triple],
                   entities: list[str], *, seed: int,
                   config: SearchConfig | None = None
                   ) -> tuple[list[Hypothesis], list[CandidateScore],
                              float, int, int | None]:
    """Fit on ``train``.  ``held`` is scored and not fitted.

    The scorer divides by the validation length, so ``train`` is
    passed as validation too.  Those validation fields are not
    read by selection.
    """
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    tracemalloc.reset_peak()
    import time
    started = time.perf_counter()
    found = score_hypotheses(
        list(train), list(train), list(entities), seed=seed)
    elapsed = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    rss = _rss_bytes()
    # Held-out scoring happens after the clock so runtime is the fit.
    candidates = [_candidate(hyp, train, held) for hyp in found
                  if (config or SearchConfig()).allows(
                      hyp.family, hyp.n_factors)
                  and hyp.family != "majority"]
    return found, candidates, elapsed, int(peak), rss


def measure_holdout(train: list[Triple], held: list[Triple],
                    entities: list[str], *, seed: int,
                    reference: tuple[str, str] | None = None,
                    config: SearchConfig | None = None
                    ) -> HoldoutRow:
    """Select on training consistency and score that hypothesis on ``held``."""
    if len(train) < 2 or len(held) < 1:
        return HoldoutRow(
            status=UNMEASURED,
            reason="train has fewer than 2 triples or held-out is empty",
            selected=None, merge=None, simpler=None,
            reference_family=None, reference_detail=None,
            hypothesis_changed=None, runtime_s=None,
            tracemalloc_peak=None, rss_bytes=None)
    overlap = {(item.subject, item.relation, item.obj) for item in train} \
        & {(item.subject, item.relation, item.obj) for item in held}
    if overlap:
        return HoldoutRow(
            status=UNMEASURED,
            reason="train and held-out share a triple",
            selected=None, merge=None, simpler=None,
            reference_family=None, reference_detail=None,
            hypothesis_changed=None, runtime_s=None,
            tracemalloc_peak=None, rss_bytes=None)
    found, candidates, elapsed, peak, rss = fit_candidates(
        train, held, entities, seed=seed, config=config)
    chosen = select_hypothesis(found, config)
    if chosen is None:
        return HoldoutRow(
            status=UNMEASURED,
            reason="no allowed hypothesis was constructed",
            selected=None, merge=None, simpler=None,
            reference_family=None, reference_detail=None,
            hypothesis_changed=None, runtime_s=elapsed,
            tracemalloc_peak=peak, rss_bytes=rss,
            alternatives=tuple(candidates))
    selected = next(item for item in candidates
                    if item.family == chosen.family
                    and item.detail == chosen.detail
                    and item.n_factors == chosen.n_factors)
    merge = next((item for item in candidates if item.family == "merge"),
                 None)
    simpler = _simpler(candidates)
    changed = None
    ref_family = ref_detail = None
    if reference is not None:
        ref_family, ref_detail = reference
        changed = (selected.family, selected.detail) != reference
    return HoldoutRow(
        status=MEASURED,
        reason=_SELECT,
        selected=selected,
        merge=merge,
        simpler=simpler,
        reference_family=ref_family,
        reference_detail=ref_detail,
        hypothesis_changed=changed,
        runtime_s=elapsed,
        tracemalloc_peak=peak,
        rss_bytes=rss,
        alternatives=tuple(candidates),
    )


def reference_selection(triples: list[Triple], entities: list[str],
                        *, seed: int,
                        config: SearchConfig | None = None
                        ) -> tuple[str, str] | None:
    """Hypothesis the full observation would select.  Not a held-out score."""
    if len(triples) < 2:
        return None
    found = score_hypotheses(
        list(triples), list(triples), list(entities), seed=seed)
    chosen = select_hypothesis(found, config)
    if chosen is None:
        return None
    return chosen.family, chosen.detail


def random_split(triples: list[Triple], seed: int,
                 train_fraction: float
                 ) -> tuple[list[Triple], list[Triple]]:
    """Shuffle with ``numpy`` Generator(seed) and cut once.

    At least one triple stays on each side when there are two
    or more.  The fraction is not retuned after a result.
    """
    import numpy as np
    if len(triples) < 2:
        return list(triples), []
    rng = np.random.default_rng(seed)
    order = [triples[int(i)] for i in rng.permutation(len(triples))]
    n_train = int(len(order) * train_fraction)
    n_train = min(max(n_train, 1), len(order) - 1)
    return order[:n_train], order[n_train:]


def holdout_by_subject(triples: list[Triple],
                       held_subjects: set[str]
                       ) -> tuple[list[Triple], list[Triple]]:
    train = [item for item in triples if item.subject not in held_subjects]
    held = [item for item in triples if item.subject in held_subjects]
    return train, held


def name_half(entities: list[str]) -> set[str]:
    """Second half of the sorted names.  Not a structural region."""
    ordered = sorted(entities)
    return set(ordered[len(ordered) // 2:])


def follow_arc(triples: list[Triple], relation: str,
               count: int) -> list[str] | None:
    """Walk ``relation`` from the earliest name and return ``count`` visits.

    ``None`` when the walk is not a function or dies early.  The
    start is the earliest name that has the relation, so the arc
    is fixed by the graph and not by a hypothesis score.
    """
    nxt: dict[str, str] = {}
    for triple in triples:
        if triple.relation != relation:
            continue
        if triple.subject in nxt and nxt[triple.subject] != triple.obj:
            return None
        nxt[triple.subject] = triple.obj
    if not nxt or count < 1:
        return None
    start = min(nxt)
    seen = [start]
    while len(seen) < count:
        step = nxt.get(seen[-1])
        if step is None or step in seen:
            return None
        seen.append(step)
    return seen


def cycle_components(triples: list[Triple], relation: str
                     ) -> list[list[str]] | None:
    """Disjoint cycles of one relation, sorted by earliest name."""
    nxt: dict[str, str] = {}
    for triple in triples:
        if triple.relation != relation:
            continue
        if triple.subject in nxt and nxt[triple.subject] != triple.obj:
            return None
        nxt[triple.subject] = triple.obj
    pending = set(nxt)
    cycles: list[list[str]] = []
    while pending:
        start = min(pending)
        cycle = [start]
        pending.remove(start)
        while nxt.get(cycle[-1]) not in (None, start):
            step = nxt[cycle[-1]]
            if step in cycle or step not in pending:
                return None
            cycle.append(step)
            pending.remove(step)
        if nxt.get(cycle[-1]) != start:
            return None
        cycles.append(cycle)
    cycles.sort(key=lambda cycle: min(cycle))
    return cycles


def involution_half(triples: list[Triple], entities: list[str]
                    ) -> set[str] | None:
    """One side of a coordinate built from commuting involutions.

    The origin is the earliest entity name.  Each relation is a
    bit, in name order.  Entities whose last bit is 1 are held
    out.  ``None`` when an edge is not an involution, two
    relations disagree, or some entity is unreached.  This chooses
    a split.  It does not score a hypothesis.
    """
    relations = sorted({item.relation for item in triples})
    edge: dict[tuple[str, str], str] = {}
    for triple in triples:
        key = (triple.subject, triple.relation)
        if key in edge and edge[key] != triple.obj:
            return None
        edge[key] = triple.obj
    for relation in relations:
        for entity in entities:
            image = edge.get((entity, relation))
            if image is None:
                return None
            back = edge.get((image, relation))
            if back != entity:
                return None
    origin = min(entities)
    coord: dict[str, tuple[int, ...]] = {
        origin: tuple(0 for _ in relations)}
    stack = [origin]
    while stack:
        here = stack.pop()
        here_bits = coord[here]
        for bit, relation in enumerate(relations):
            image = edge[(here, relation)]
            flipped = list(here_bits)
            flipped[bit] = 1 - flipped[bit]
            found = coord.get(image)
            target = tuple(flipped)
            if found is None:
                coord[image] = target
                stack.append(image)
            elif found != target:
                return None
    if len(coord) != len(set(entities)):
        return None
    last = len(relations) - 1
    return {entity for entity, bits in coord.items() if bits[last] == 1}

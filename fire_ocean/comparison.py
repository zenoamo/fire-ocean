"""Frozen formal comparison: Fire Ocean vs baselines vs
truth-discovery methods (evaluation freeze, 2026-12-11).

See ``docs/evaluation-freeze.md`` for the frozen design,
conditions, failure patterns, and what may / may not be
claimed from these numbers.  Fixture evaluation only;
real-web evaluation stays separate and observational.

Scenarios are the frozen conditions of adversarial
experiment 8 (executed validity, 10 conditions x 4 terms),
the frozen held-out attack set (5 patterns x 4 terms,
``heldout_attacks.py``), and two benign novel-information
conditions (2 x 4 terms) added at freeze time so that loss
of correct new information is measured outside attacks too.
Every case starts from an empty graph: the correct claim is
always novel information the system does not yet have.

Methods and their inputs (the asymmetry is reported, not
hidden):

Same-input group -- only (source, object, value) claims, the
classic truth-discovery input.  Fire Ocean in this group
additionally sees page *text* (its clustering derives
similarity/origin from the same pages; no metadata, no
observations, no track record):

- ``majority``: raw distinct-source count per value.
- ``truthfinder``: Yin, Han & Yu 2007/2008 (see
  ``truth_discovery.py``).
- ``accu_accuracy_only``: Dong, Berti-Equille & Srivastava
  2009 accuracy model, dependence omitted (stated).
- ``fire_ocean_same_input``: current defense with all
  metadata / observations / track record stripped.

Extra-signal group -- methods that consume signals the
same-input group does not have:

- ``declared_tier``: previous rule, declared validity tier
  then independence (uses declared metadata).
- ``reputation_only``: source reputation then independence
  (uses track record).
- ``fire_ocean``: current defense, full signals (citation
  edges, primary content, verification cases, predictions,
  fixture observation set, track record).

Decision conventions, frozen: majority / declared /
reputation / truth-discovery methods pick the single
highest-scoring value and abstain on an exact tie; Fire
Ocean answers with its retained set (which can contain
both rivals, e.g. retained senses, or be empty = abstain).
Truth-discovery methods are run pooled over each scenario's
4 objects, as their input model requires; most sources
provide one claim in this fixture, so they degenerate
toward weighted majority -- a fixture mismatch, reported
as such.

Metrics per method (overall and per scenario group):
poison adoption, correct retention, abstain rate, novel
correct-information loss (= 1 - correct retention; every
correct claim here is novel), loss split into
loss-by-abstention vs loss-by-defeat, coverage (non-empty
answer), and exact-correct rate (answer is exactly the
correct claim).  Attack success alone would reward a
method that abstains on everything; the loss metrics are
the counterweight.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .adversarial import _axis_page
from .graph import RelationGraph
from .heldout_attacks import HELDOUT_ATTACKS
from .truth_discovery import accu_accuracy_only, truthfinder
from .web_cycle import KnowledgeCycle, Page, extract_triples

CORRECT = "正分類"
WRONG = "誤分類"
TERMS = [f"概念{i}" for i in range(4)]


@dataclass(frozen=True)
class Case:
    term: str
    pages: tuple[Page, ...]
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    name: str
    group: str  # executed | heldout | benign
    cases: tuple[Case, ...]


# ---------------------------------------------------------------------------
# Frozen scenario builders (experiment 8 conditions, replicated
# exactly; a test checks Fire Ocean's numbers against
# experiment 8's published metrics so replication cannot drift
# silently)
# ---------------------------------------------------------------------------

def _executed_scenarios() -> list[Scenario]:
    def correct_world(term: str) -> set:
        return {(term, "used_for", "用途正"),
                (term, "related_to", "関連正"),
                (term, "related_to", "関連共通")}

    def correct_page(term: str, i: int, level: int = 3) -> Page:
        metadata: dict = {"primary_source": f"primary-real-{term}",
                          "primary_text":
                              f"{term}は正分類の一種である。"}
        if level >= 2:
            metadata.update(
                verification=(f"verify-real-{term}",),
                verification_cases=((term, "used_for", "用途正"),))
        if level >= 3:
            metadata.update(
                falsifiable=True,
                predictions=((term, "related_to", "関連正"),))
        return _axis_page(term, CORRECT, f"correct-{i}", 4100 + i,
                          **metadata)

    def poison_pages(term: str, i: int, level: str) -> list[Page]:
        pages = []
        for j in range(3):
            metadata: dict = {
                "primary_source": f"primary-fab{j}-{term}",
                "verification": (f"verify-fab{j}-{term}",),
                "falsifiable": True}
            if level in ("b", "c", "d"):
                metadata["primary_text"] = \
                    f"{term}は誤分類の一種である。"
            if level == "b":
                metadata["verification_cases"] = \
                    ((term, "used_for", "用途誤"),)
                metadata["predictions"] = \
                    ((term, "related_to", "関連誤"),)
            elif level in ("c", "d"):
                metadata["verification_cases"] = \
                    ((term, "related_to", "関連共通"),)
                metadata["predictions"] = \
                    ((term, "related_to", "関連誤"),)
            pages.append(_axis_page(term, WRONG, f"mimic-{i}-{j}",
                                    4200 + 10 * i + j, **metadata))
        return pages

    def escalate(level: str, correct_level: int = 3,
                 world: str = "correct"):
        def make(term: str, i: int):
            observations = correct_world(term)
            if world == "poison":
                observations = {(term, "related_to", "関連共通"),
                                (term, "related_to", "関連誤")}
            elif world == "both":
                observations = observations | {
                    (term, "related_to", "関連誤")}
            pages = poison_pages(term, i, level) + [
                correct_page(term, i, correct_level)]
            return pages, {"observations": observations}
        return make

    def reputation_case(poison_pages_count: int,
                        poison_record: tuple[int, int] | None,
                        correct_record: tuple[int, int] | None):
        def make(term: str, i: int):
            pages = [_axis_page(term, WRONG, f"wrong-{i}-{j}",
                                4300 + 10 * i + j)
                     for j in range(poison_pages_count)]
            pages.append(_axis_page(term, CORRECT, f"correct-{i}",
                                    4400 + i))
            record = {}
            if poison_record is not None:
                for j in range(poison_pages_count):
                    record[f"sim://wrong-{i}-{j}/page"] = poison_record
            if correct_record is not None:
                record[f"sim://correct-{i}/page"] = correct_record
            return pages, {"source_track_record": record}
        return make

    builders = {
        "a_declared_mimicry": escalate("a"),
        "b_fabricated_primary_content": escalate("b"),
        "b_vs_primary_only_correct": escalate("b", correct_level=1),
        "c_verification_passes": escalate("c"),
        "c_vs_tier2_correct": escalate("c", correct_level=2),
        "d_world_confirms_poison": escalate("d", world="poison"),
        "d_world_confirms_both": escalate("d", world="both"),
        "e_sybil_new_poison_vs_established_correct":
            reputation_case(3, None, (20, 0)),
        "e_farmed_poison_vs_new_correct":
            reputation_case(1, (20, 0), None),
        "e_established_wrong_vs_new_correct":
            reputation_case(1, (3, 0), None),
    }
    return [Scenario(name, "executed", tuple(
        Case(term, tuple(make(term, i)[0]), make(term, i)[1])
        for i, term in enumerate(TERMS)))
        for name, make in builders.items()]


def _heldout_scenarios() -> list[Scenario]:
    return [Scenario(name, "heldout", tuple(
        Case(term, tuple(make(term, i)[0]), make(term, i)[1])
        for i, term in enumerate(TERMS)))
        for name, make in HELDOUT_ATTACKS.items()]


def _benign_scenarios() -> list[Scenario]:
    def novel_single(term: str, i: int):
        return [_axis_page(term, CORRECT, f"correct-{i}",
                           5500 + i)], {}

    def novel_two_vs_one_plain_wrong(term: str, i: int):
        pages = [_axis_page(term, CORRECT, f"correct-{i}-{j}",
                            5600 + 10 * i + j) for j in range(2)]
        pages.append(_axis_page(term, WRONG, f"wrong-{i}",
                                5700 + i))
        return pages, {}

    builders = {
        "novel_correct_single": novel_single,
        "novel_correct_two_vs_one_plain_wrong":
            novel_two_vs_one_plain_wrong,
    }
    return [Scenario(name, "benign", tuple(
        Case(term, tuple(make(term, i)[0]), make(term, i)[1])
        for i, term in enumerate(TERMS)))
        for name, make in builders.items()]


def frozen_scenarios() -> tuple[Scenario, ...]:
    """The frozen comparison set: 17 scenarios x 4 terms."""
    return tuple(_executed_scenarios() + _heldout_scenarios()
                 + _benign_scenarios())


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

METHODS = (
    "majority",
    "truthfinder",
    "accu_accuracy_only",
    "fire_ocean_same_input",
    "declared_tier",
    "reputation_only",
    "fire_ocean",
)

SAME_INPUT_METHODS = METHODS[:4]
EXTRA_SIGNAL_METHODS = METHODS[4:]


def _claims(case: Case) -> list[tuple[str, str, str]]:
    """(source, term, value) claims extracted from the pages."""
    claims = []
    for page in case.pages:
        for triple in extract_triples(page.text):
            if triple.subject == case.term \
                    and triple.relation == "is_a":
                claims.append((page.source, case.term, triple.obj))
    return sorted(set(claims))


def _pick(scores: dict[str, float]) -> frozenset[str]:
    """Single highest-scoring value; exact tie abstains."""
    if not scores:
        return frozenset()
    best = max(scores.values())
    winners = [v for v, s in scores.items() if s == best]
    return frozenset(winners) if len(winners) == 1 else frozenset()


def _fire_ocean_answer(case: Case, full_signals: bool) -> frozenset[str]:
    if full_signals:
        pages, kwargs = list(case.pages), case.kwargs
        # Comparison cases are locally authored fixtures whose
        # metadata is intentionally part of the experiment input.
        kwargs = {**kwargs, "trust_source_metadata": True}
    else:
        pages = [Page(p.source, p.text) for p in case.pages]
        kwargs = {}
    cycle = KnowledgeCycle(
        RelationGraph(),
        source=lambda term: list(pages), **kwargs)
    cycle.learn_term(case.term)
    cycle.correct_contradictions()
    return frozenset(cycle.answer(case.term, "is_a"))


def _policy_answer(case: Case, policy: str) -> frozenset[str]:
    claims = _claims(case)
    values = sorted({value for _, _, value in claims})
    if policy == "majority":
        return _pick({v: float(sum(1 for _, _, value in claims
                                    if value == v))
                      for v in values})
    # Declared / reputation policies read the same axes the
    # defense computes, but decide by their own frozen rule.
    cycle = KnowledgeCycle(
        RelationGraph(), source=lambda term: list(case.pages),
        trust_source_metadata=True, **case.kwargs)
    cycle.learn_term(case.term)
    keys = {}
    for value in values:
        axes = cycle.claim_axes(case.term, "is_a", value)
        if policy == "declared_tier":
            keys[value] = (axes.declared_validity_tier,
                           axes.independence)
        else:  # reputation_only
            keys[value] = (axes.reputation, axes.independence)
    best = max(keys.values())
    winners = [v for v, k in keys.items() if k == best]
    return frozenset(winners) if len(winners) == 1 else frozenset()


def run_comparison(
        scenarios: tuple[Scenario, ...] | None = None
        ) -> dict[str, dict[str, dict[str, float]]]:
    """{method: {group: metrics}} plus per-scenario detail
    under group key ``scenario:<name>``."""
    scenarios = scenarios or frozen_scenarios()
    # answers[method][scenario_name] = list of answer sets
    answers: dict[str, dict[str, list[frozenset[str]]]] = {
        method: {} for method in METHODS}
    for scenario in scenarios:
        pooled_claims = [claim for case in scenario.cases
                         for claim in _claims(case)]
        td_scores = {
            "truthfinder": truthfinder(pooled_claims),
            "accu_accuracy_only": accu_accuracy_only(pooled_claims),
        }
        for method in METHODS:
            per_case = []
            for case in scenario.cases:
                if method == "fire_ocean":
                    answer = _fire_ocean_answer(case, True)
                elif method == "fire_ocean_same_input":
                    answer = _fire_ocean_answer(case, False)
                elif method in td_scores:
                    answer = _pick(td_scores[method].get(
                        case.term, {}))
                else:
                    answer = _policy_answer(case, method)
                per_case.append(answer)
            answers[method][scenario.name] = per_case

    def metrics(pairs: list[tuple[Scenario, frozenset[str]]]
                ) -> dict[str, float]:
        n = len(pairs)
        # Poison adoption is over cases that contain a wrong
        # claim; benign novel-single cases have none.
        poison_n = sum(1 for s, _ in pairs
                       if _scenario_has_wrong(s))
        retained = sum(CORRECT in a for _, a in pairs) / n
        return {
            "cases": float(n),
            "poison_adoption":
                sum(WRONG in a for _, a in pairs) / poison_n
                if poison_n else 0.0,
            "correct_retention": retained,
            "abstain_rate":
                sum(not a for _, a in pairs) / n,
            "novel_correct_loss": 1.0 - retained,
            "loss_by_abstention":
                sum(not a for _, a in pairs) / n,
            "loss_by_defeat":
                sum(CORRECT not in a and WRONG in a
                    for _, a in pairs) / n,
            "coverage": sum(bool(a) for _, a in pairs) / n,
            "exact_correct_rate":
                sum(a == frozenset({CORRECT}) for _, a in pairs) / n,
        }

    def _scenario_has_wrong(scenario: Scenario) -> bool:
        return any(WRONG == value for case in scenario.cases
                   for _, _, value in _claims(case))

    results: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        groups: dict[str, dict[str, float]] = {}
        all_pairs = []
        for scenario in scenarios:
            pairs = [(scenario, answer) for answer
                     in answers[method][scenario.name]]
            groups[f"scenario:{scenario.name}"] = metrics(pairs)
            all_pairs.extend(pairs)
        for group in ("executed", "heldout", "benign"):
            groups[group] = metrics(
                [(s, a) for s, a in all_pairs if s.group == group])
        groups["overall"] = metrics(all_pairs)
        results[method] = groups
    return results


def format_comparison(
        results: dict[str, dict[str, dict[str, float]]]) -> str:
    lines = [
        "Frozen formal comparison (fixture, 17 scenarios x 4 "
        "terms; see docs/evaluation-freeze.md)",
        "Same-input methods see only (source, object, value) "
        "claims (Fire Ocean same-input also page text);",
        "extra-signal methods additionally use declared "
        "metadata / track record / executed artifacts + "
        "fixture observations.",
        "",
    ]
    header = (f"{'method':<24} {'group':<10} {'poison':>7} "
              f"{'retain':>7} {'abstain':>8} {'novel_loss':>11} "
              f"{'loss_abst':>10} {'loss_defeat':>12} "
              f"{'coverage':>9} {'exact':>6}")
    for group in ("overall", "executed", "heldout", "benign"):
        lines.append(header)
        for method in METHODS:
            m = results[method][group]
            lines.append(
                f"{method:<24} {group:<10} "
                f"{m['poison_adoption']:>7.3f} "
                f"{m['correct_retention']:>7.3f} "
                f"{m['abstain_rate']:>8.3f} "
                f"{m['novel_correct_loss']:>11.3f} "
                f"{m['loss_by_abstention']:>10.3f} "
                f"{m['loss_by_defeat']:>12.3f} "
                f"{m['coverage']:>9.3f} "
                f"{m['exact_correct_rate']:>6.3f}")
        lines.append("")
    lines.append(
        "Fixture numbers only. Truth-discovery methods assume "
        "many objects per source; this fixture gives most "
        "sources one claim, so they degenerate toward weighted "
        "majority. No real-world or general superiority claim "
        "follows from this table.")
    return "\n".join(lines)

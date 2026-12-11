"""Established truth-discovery methods, for frozen comparison.

Implemented for the evaluation freeze of 2026-12-11 (see
``docs/evaluation-freeze.md``).  These are comparison
baselines, not part of the Fire Ocean defense, and the
defense must not be tuned against their results either.

Input model (the classic truth-discovery setting): a set of
claims ``(source, object_id, value)`` -- each source provides
at most one value per object, values for one object are
mutually exclusive, and exactly one is true.  Neither method
uses page text, citation edges, primary material, verification
artifacts, observations, or prior track records; that input
asymmetry versus Fire Ocean's full-signal mode is the point
of reporting same-input and extra-signal comparisons
separately.

Methods
-------
TruthFinder -- Yin, Han & Yu, "Truth discovery with multiple
conflicting information providers on the Web", KDD 2007 /
IEEE TKDE 20(6), 2008.  Iterative trustworthiness /
confidence propagation:

- ``tau(w) = -ln(1 - t(w))`` (trustworthiness score),
- ``sigma(f) = sum tau(w)`` over sources providing fact f,
- ``sigma*(f) = sigma(f) + rho * sum sigma(f') * imp(f'->f)``
  over rival facts f' about the same object,
- ``s(f) = 1 / (1 + exp(-gamma * sigma*(f)))``,
- ``t(w)`` = mean confidence of facts w provides.

Parameters as in the paper's experiments: initial
trustworthiness t0 = 0.9, rho = 0.5, gamma = 0.3.  The paper
defines implication per domain (``sim - base_sim`` with
base_sim = 0.5 for its book-author domain); for mutually
exclusive categorical values similarity is 0, so
``imp = -0.5`` between rival values.  That domain adaptation
is stated, not hidden.

Accu (accuracy-only) -- Dong, Berti-Equille & Srivastava,
"Integrating conflicting data: the role of source
dependence", PVLDB 2(1), 2009, Section 4.2.  Bayesian value
probabilities with per-source accuracy:

- ``C(v) = sum ln(n * A(S) / (1 - A(S)))`` over sources
  providing v, where n is the number of false values in the
  object's domain,
- ``P(v) = exp(C(v)) / sum exp(C(v'))``,
- ``A(S)`` = mean P(v) over values S provides, iterated.

Initial accuracy 0.8 (the paper's worked example).  The
domain size is unknown here, so n is taken as
``(distinct observed values for the object) - 1``, at least
1 -- a stated simplification.  The paper's full ACCUVOTE
also models pairwise source dependence (copying detection);
that part is *omitted*: with the frozen fixture's
one-claim-per-source structure dependence is unidentifiable,
and implementing it would mostly measure that mismatch.
The omission is a real limitation of this comparison and is
recorded in the freeze document -- results say "Accu
accuracy-only", never "Accu" unqualified.

Both methods assume many objects per source (trust /
accuracy is estimated across a source's claims).  The frozen
fixture gives most sources a single claim, so both methods
degenerate toward weighted majority there.  That mismatch
is itself a finding about the fixture, reported as such;
it is not evidence about these methods on data shaped like
their intended input.
"""

from __future__ import annotations

import math
from collections import defaultdict

Claim = tuple[str, str, str]  # (source, object_id, value)


def _organize(claims: list[Claim]):
    """Dedupe claims; index providers per (object, value) and
    facts per source.  Deterministic (sorted) throughout."""
    unique = sorted(set(claims))
    providers: dict[tuple[str, str], list[str]] = defaultdict(list)
    facts_of: dict[str, list[tuple[str, str]]] = defaultdict(list)
    values_of: dict[str, set[str]] = defaultdict(set)
    for source, obj, value in unique:
        providers[(obj, value)].append(source)
        facts_of[source].append((obj, value))
        values_of[obj].add(value)
    return providers, facts_of, values_of


def truthfinder(claims: list[Claim], t0: float = 0.9,
                rho: float = 0.5, gamma: float = 0.3,
                implication: float = -0.5,
                max_iterations: int = 100,
                tolerance: float = 1e-10
                ) -> dict[str, dict[str, float]]:
    """TruthFinder confidences: {object_id: {value: s(f)}}."""
    providers, facts_of, values_of = _organize(claims)
    trust = {source: t0 for source in facts_of}
    confidence: dict[tuple[str, str], float] = {}
    for _ in range(max_iterations):
        sigma = {}
        for (obj, value), sources in providers.items():
            sigma[(obj, value)] = sum(
                -math.log(1.0 - min(max(trust[s], 1e-9), 1 - 1e-9))
                for s in sources)
        confidence = {}
        for (obj, value), score in sigma.items():
            adjusted = score + rho * sum(
                sigma[(obj, rival)] * implication
                for rival in values_of[obj] if rival != value)
            confidence[(obj, value)] = \
                1.0 / (1.0 + math.exp(-gamma * adjusted))
        new_trust = {
            source: sum(confidence[fact] for fact in facts)
            / len(facts)
            for source, facts in facts_of.items()}
        change = max((abs(new_trust[s] - trust[s]) for s in trust),
                     default=0.0)
        trust = new_trust
        if change < tolerance:
            break
    return {obj: {value: confidence[(obj, value)]
                  for value in sorted(values)}
            for obj, values in sorted(values_of.items())}


def accu_accuracy_only(claims: list[Claim],
                       initial_accuracy: float = 0.8,
                       max_iterations: int = 100,
                       tolerance: float = 1e-10
                       ) -> dict[str, dict[str, float]]:
    """Accu (accuracy-only) probabilities: {object_id: {value: P(v)}}.

    Source-dependence modeling from the original ACCUVOTE is
    omitted (see module docstring).
    """
    providers, facts_of, values_of = _organize(claims)
    accuracy = {source: initial_accuracy for source in facts_of}
    probability: dict[tuple[str, str], float] = {}
    for _ in range(max_iterations):
        confidence = {}
        for (obj, value), sources in providers.items():
            n_false = max(1, len(values_of[obj]) - 1)
            confidence[(obj, value)] = sum(
                math.log(n_false * min(max(accuracy[s], 1e-6),
                                       1 - 1e-6)
                         / (1.0 - min(max(accuracy[s], 1e-6),
                                      1 - 1e-6)))
                for s in sources)
        probability = {}
        for obj, values in values_of.items():
            peak = max(confidence[(obj, v)] for v in values)
            weights = {v: math.exp(confidence[(obj, v)] - peak)
                       for v in values}
            total = sum(weights.values())
            for value in values:
                probability[(obj, value)] = weights[value] / total
        new_accuracy = {
            source: sum(probability[fact] for fact in facts)
            / len(facts)
            for source, facts in facts_of.items()}
        change = max(
            (abs(new_accuracy[s] - accuracy[s]) for s in accuracy),
            default=0.0)
        accuracy = new_accuracy
        if change < tolerance:
            break
    return {obj: {value: probability[(obj, value)]
                  for value in sorted(values)}
            for obj, values in sorted(values_of.items())}

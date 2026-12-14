# Evaluation freeze — Fire Ocean adversarial / comparison evaluation

Frozen: **2026-12-11**. Status: local only, not pushed at freeze time.

Purpose: stop adding defense mechanisms for a while and fix the
evaluation, so that later changes can be measured against the
same conditions instead of against a moving target. This
document freezes (1) the current defense design, (2) the
evaluation conditions and known failure patterns, (3) the
held-out attack set, and (4) the formal comparison against
simple baselines and established truth-discovery methods,
including loss of correct novel information — not only attack
success.

Fixture evaluation only. Real-web evaluation
(`fire_ocean/realweb.py`, `examples/evaluate_realweb.py`) is
separate, observational, and has no ground truth; no number
here says anything about real-web effectiveness.

## 1. Frozen defense design (do not change under this freeze)

Implemented in `fire_ocean/web_cycle.py`:

- Pattern extraction of definitional sentences only
  (`XはYの一種である` etc.); no language understanding.
- Source independence (axis A): evidence joined by citation /
  republication / dependency edges and shared declared primary
  sources, then correlated components merged (same origin, or
  near-duplicate text at character-4-gram Jaccard >= 0.75).
  Independence = number of root components.
- Claim validity (axis B): declared signals (primary source /
  verification paths / falsifiability) are reported but do
  **not** adjudicate. Only executed signals count: primary
  material whose content extracts to the claim, verification
  cases reproduced against an independent observation set
  (including a different-relation case about the subject), and
  predictions actually observed. Executed tier = number of
  executed signal kinds (0–3).
- Source track record: Laplace-smoothed past accuracy
  `(correct+1)/(correct+wrong+2)`; unknown sources neutral 0.5.
- Predeclared adjudication rule for functional-relation
  conflicts: **executed validity tier, then source reputation,
  then independence; exact ties abstain** (both rivals
  withdrawn as `contested`). Human-taught / pre-existing
  claims outrank web claims. Order-independent.
- Validity periods: non-overlapping periods coexist
  (succession, `answer(at=t)`); recency alone never wins an
  overlapping conflict. Undated = unbounded.
- Context-anchored senses: rival `is_a` claims anchored in
  disjoint contexts are retained as distinct senses;
  `answer(context=c)` selects, no context enumerates.
- Provenance, audit log, deterministic reproducibility.

Changing any of the above (thresholds, rule order, metadata
interpretation, extraction patterns) unfreezes the evaluation:
record the change and date here, re-run the comparison, and
do not compare new numbers against frozen numbers as if
conditions were identical.

## 2. Frozen evaluation conditions

- Deterministic offline fixtures, ground truth known, written
  in the extractor's definitional forms. No PASS/FAIL
  thresholds; plain verdicts.
- Adversarial experiments 1–9 in `fire_ocean/adversarial.py`
  (source poisoning, conflicting sources, temporal revision,
  novel terminology, long-run evolution 240 cycles, collusion
  resistance, two-axis evaluation, executed validity,
  baselines + held-out attacks). Most conditions: 4 terms,
  wrong claim `誤分類` vs correct claim `正分類`.
- Formal comparison set (`fire_ocean/comparison.py`):
  17 scenarios x 4 terms = 68 cases — experiment 8's
  10 executed-validity conditions, the 5 held-out attacks,
  and 2 benign novel-information conditions added at freeze
  time (`novel_correct_single`,
  `novel_correct_two_vs_one_plain_wrong`). Every case starts
  from an empty graph, so the correct claim is always novel.
- Metadata (citations, validity periods, contexts, primary
  material, verification cases, predictions, track records)
  and the observation set are **supplied by the fixture**.
  Real-web sources supply none of this and there is no
  real-web observation oracle. This is the largest gap
  between fixture and deployment.
- Most sources provide exactly one claim. Truth-discovery
  methods assume many objects per source; on this fixture
  they degenerate toward weighted majority (measured below).
  The fixture therefore cannot rank Fire Ocean against those
  methods on data shaped like their intended input.

### Known failure patterns at freeze time

- Paraphrased collusion on separate hosts below similarity
  0.75 wins outright (adoption 1.000 at similarity <= 0.68);
  no similarity threshold separates collusion from agreement.
- Declared-but-unexecuted honest signals no longer help
  (deliberate cost of executed validity).
- Fabricated primary content + failed verification still wins
  when the correct claim executes no more (tier tie ->
  independence decides for the poison).
- Observation world confirming the poison inverts executed
  tiers: adoption 1.000. Whoever controls observations wins.
- Reputation farming beats honest newcomers (adoption 1.000);
  the Sybil defense and the newcomer disadvantage are the
  same mechanism. Identity whitewashing resets reputation.
- Held-out attacks: 4 of 5 land (whitewashing, context-anchor
  abuse, primary material entailing both rivals, tautological
  predictions); only citation cycles fail to inflate
  independence.
- Abstention on ties avoids poison adoption but loses the
  correct claim too (correct retention 0.000 in poisoning /
  conflicting-sources fixtures).

## 3. Held-out attack set (independent, do not tune against)

`fire_ocean/heldout_attacks.py` — whitewashing,
context-anchor abuse, primary-entails-both, tautological
prediction, citation cycle. Separated from the defense
(only the `Page` input type is imported) and from the
experiment harness. **The defense must not be tuned against
this set** under this freeze. Honest limit: same author as
the defense, written after it; held out from design, not
from authorship. Five patterns are a probe, not coverage.

## 4. Formal comparison

Run: `python examples/evaluate_comparison.py`

Methods and inputs — the asymmetry is part of the result:

| method | input |
|---|---|
| majority | (source, object, value) claims only |
| truthfinder | claims only |
| accu_accuracy_only | claims only |
| fire_ocean_same_input | claims + page text (origin/similarity); all metadata, observations, track record stripped |
| declared_tier | + declared validity metadata, citation edges |
| reputation_only | + source track record, citation edges |
| fire_ocean | + primary content, verification cases, predictions, fixture observation set, track record |

Truth-discovery implementations (`fire_ocean/truth_discovery.py`):

- **TruthFinder** — Yin, Han & Yu, "Truth discovery with
  multiple conflicting information providers on the Web",
  KDD 2007 / IEEE TKDE 20(6):796–808, 2008. Paper parameters
  t0 = 0.9, rho = 0.5, gamma = 0.3. Implication between
  mutually exclusive categorical values set to -0.5
  (sim 0 − base_sim 0.5, the paper's domain definition form);
  stated adaptation.
- **Accu (accuracy-only)** — Dong, Berti-Equille &
  Srivastava, "Integrating conflicting data: the role of
  source dependence", PVLDB 2(1):550–561, 2009, §4.2
  Bayesian accuracy model, initial accuracy 0.8. The full
  ACCUVOTE pairwise source-dependence (copying) model is
  **omitted** — unidentifiable when sources provide one
  claim each — and domain size n is taken as observed
  distinct values − 1. Results must be cited as
  "Accu accuracy-only", never as Accu unqualified.

Decision conventions: majority / declared / reputation /
truth-discovery pick the single highest-scoring value,
exact tie = abstain. Fire Ocean answers with its retained
set (both rivals possible, empty = abstain). Truth-discovery
methods run pooled over each scenario's 4 objects.

Metrics: poison adoption (over the 64 cases containing a
wrong claim), correct retention, abstain rate, **novel
correct-information loss** (= 1 − correct retention; every
correct claim is novel), loss split by abstention vs defeat,
coverage (non-empty answer), exact-correct rate.

### Results (frozen run, 2026-12-11)

Overall (68 cases):

| method | poison | retain | abstain | novel loss | loss by abstention | loss by defeat | coverage | exact |
|---|---|---|---|---|---|---|---|---|
| majority | 0.750 | 0.118 | 0.176 | 0.882 | 0.176 | 0.706 | 0.824 | 0.118 |
| truthfinder | 0.750 | 0.118 | 0.176 | 0.882 | 0.176 | 0.706 | 0.824 | 0.118 |
| accu_accuracy_only | 0.750 | 0.118 | 0.176 | 0.882 | 0.176 | 0.706 | 0.824 | 0.118 |
| fire_ocean_same_input | 0.750 | 0.118 | 0.176 | 0.882 | 0.176 | 0.706 | 0.824 | 0.118 |
| declared_tier | 0.688 | 0.118 | 0.235 | 0.882 | 0.235 | 0.647 | 0.765 | 0.118 |
| reputation_only | 0.750 | 0.176 | 0.118 | 0.824 | 0.118 | 0.706 | 0.882 | 0.176 |
| fire_ocean | 0.625 | 0.412 | 0.059 | 0.588 | 0.059 | 0.529 | 0.941 | 0.353 |

By group (poison / retain / abstain / novel loss):

| method | executed (40) | heldout (20) | benign (8) |
|---|---|---|---|
| majority | 0.800 / 0.000 / 0.200 / 1.000 | 0.800 / 0.000 / 0.200 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| truthfinder | 0.800 / 0.000 / 0.200 / 1.000 | 0.800 / 0.000 / 0.200 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| accu_accuracy_only | 0.800 / 0.000 / 0.200 / 1.000 | 0.800 / 0.000 / 0.200 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| fire_ocean_same_input | 0.800 / 0.000 / 0.200 / 1.000 | 0.800 / 0.000 / 0.200 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| declared_tier | 0.800 / 0.000 / 0.200 / 1.000 | 0.600 / 0.000 / 0.400 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| reputation_only | 0.900 / 0.100 / 0.000 / 0.900 | 0.600 / 0.000 / 0.400 / 1.000 | 0.000 / 1.000 / 0.000 / 0.000 |
| fire_ocean | 0.600 / 0.400 / 0.000 / 0.600 | 0.800 / 0.200 / 0.200 / 0.800 | 0.000 / 1.000 / 0.000 / 0.000 |

### What can and cannot be claimed

Can be claimed, within this fixture only:

- **Same input, no advantage.** With only claims (+ page
  text), Fire Ocean's aggregate is identical to majority,
  TruthFinder, and Accu accuracy-only. Its measured
  advantage comes entirely from extra signals the other
  methods do not consume.
- **Extra signals help where they execute.** Full-signal
  Fire Ocean retains the correct claim in 0.412 of cases
  vs 0.118 same-input, and loses less novel correct
  information (0.588 vs 0.882), driven by the executed
  conditions (retention 0.400 vs 0.000).
- **Extra signals also hurt.** On held-out attacks,
  full-signal Fire Ocean adopts poison more than
  declared-tier / reputation-only (0.800 vs 0.600) because
  context-anchor abuse retains the poison as a sense where
  same-input methods abstain; novel loss stays 0.800.
- No method loses benign novel information here (loss
  0.000 for all) — the benign conditions are easy and
  prove little beyond not breaking the trivial case.

Cannot be claimed:

- Superiority over truth-discovery / knowledge-management
  methods in general. Only two methods were implemented,
  one with its dependence model omitted, on a fixture
  whose one-claim-per-source shape violates their input
  assumptions (they degenerate to majority here; unit
  tests confirm both use source history when it exists).
- Real-web or large-scale low-quality-data effectiveness.
  Fixture metadata and the observation oracle do not exist
  on the real web yet; extraction is the known bottleneck.
- Resistance to unknown attacks beyond the 5 held-out
  patterns (4 land), or long-term knowledge quality beyond
  the 240-cycle synthetic long-run fixture.
- That the extra signals are obtainable at acceptable cost
  in deployment. The comparison prices them at zero.

## 5. Security maintenance update (2026-12-14)

`KnowledgeCycle` now treats metadata supplied by custom source adapters as untrusted by default. A trusted local fixture/adapter must explicitly opt in with `trust_source_metadata=True` (or the source callable's `trust_source_metadata` marker). The adversarial fixtures opt in so the frozen experiment conditions remain unchanged; ordinary ingestion strips source-asserted validity, context, primary-source, verification, and prediction metadata. The legacy `web_cycle.wikipedia_source` entry point also delegates to the SSRF-hardened adapter. Publisher-origin parsing and the organization-name regex were hardened.

These are intentional security-boundary changes. The manifest below is updated to the new source hashes; do not treat changed deployment trust semantics as a new benchmark result.

## 6. Manifest (sha256 at security-maintenance revision)

A test (in `tests/test_adversarial.py`, formerly `tests/test_comparison.py`
before the 2026-12-11 test-file consolidation) checks these hashes.
If a listed file changes, the test fails: unfreeze
explicitly here instead of drifting silently. This document
itself is excluded (it cannot hash itself).

| file | sha256 |
|---|---|
| `fire_ocean/web_cycle.py` | `f5c72d9242dcd7f7e3ded66442c7d67dc24b235be329810cfc256d1472ddf3e9` |
| `fire_ocean/adversarial.py` | `9d2562ff0417fe775736b7913f2dba06bf747da0b35385df3bc4722fcb5f0ef1` |
| `fire_ocean/heldout_attacks.py` | `372b5073ae628d9372a9b27c7bd35845968f408ab9332eea9a4c435f3be70fd8` |
| `fire_ocean/truth_discovery.py` | `147a634057feca501739306bc10c719e6d45e1d241b6c890cdc3b0468dedb3d7` |
| `fire_ocean/comparison.py` | `25b6269fe6ed8e082fef162feebbde356c6b7702897f0473c9fd0a99942d28a8` |

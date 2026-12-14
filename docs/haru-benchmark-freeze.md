# HARU benchmark freeze v1

Frozen 2026-12-14. No sealed-set content is used in any
suite below, and nothing here was tuned against it.

One command runs every suite end-to-end through the tiered
router (`TieredRouter`, labelled `StubLLM` simulation — no
real model call) and prints a table plus JSON:

```bash
python examples/haru_benchmark_freeze.py            # table + JSON
python examples/haru_benchmark_freeze.py --json     # JSON only
python examples/haru_benchmark_gate.py              # regression gate
```

The gate compares against
`benchmarks/haru-freeze-v1/manifest.json` (suite sizes,
SHA256 of every suite definition / runner / gate / relevant
HARU source file, and thresholds) and exits nonzero if any
suite's false positives rise above the frozen maximum or
precision / recall / routing accuracy falls below the frozen
minimum. Hash drift against the freeze is a warning by
default (`--strict-hashes` makes it fail), because a source
change that improves the numbers should be re-frozen
deliberately (`--write-manifest`), not silently. Latency is
measured per run and deliberately not frozen.

## Suites

| suite | definition | n | positive means |
|---|---|---:|---|
| case72 | `examples/haru_false_reject_eval.py` | 72 | admitted as fact |
| domain80 | `examples/haru_domain_eval.py` | 80 | admitted as fact |
| prose50 | `examples/haru_prose_eval.py` | 50 | admitted as fact |
| metaphor60 | extracted from `tests/test_haru_metaphor_suspect.py` | 60 | admitted as fact |
| tiered200 | `examples/haru_tiered_demo.py` mixed corpus ×10 | 200 | admitted at tier 1 |
| combined202 | prose50 + case72 + domain80, one router | 202 | admitted as fact |

"Admitted as fact" is gate PASS with every claim asserted;
stored-nonfact / held / blocked are all non-positives.
metaphor60 is 30 markerless-metaphor + 30 literal copula
cases: the source test file holds 40 literal cases, and the
frozen suite uses the first 30 for a balanced 60 (the
remaining 10 stay unit-test-only). tiered200's positive is
tier-1 admission (fact or stored-nonfact) against the
corpus's expected admit/escalate/block category, with exact
routing accuracy reported separately.

## Frozen numbers

| suite | TP | FP | FN | TN | precision | recall | fast | escalated | human |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| case72 | 26 | **0** | 10 | 36 | 1.000 | 0.722 | 0.569 | 0.431 | 0.278 |
| domain80 | 40 | **0** | 0 | 40 | 1.000 | 1.000 | 0.925 | 0.075 | 0.037 |
| prose50 | 4 | **0** | 5 | 41 | 1.000 | 0.444 | 0.680 | 0.320 | 0.260 |
| metaphor60 | 30 | **0** | 0 | 30 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| tiered200 | 90 | **0** | 10 | 100 | 1.000 | 0.900 | 0.600 | 0.400 | 0.150 |
| combined202 | 70 | **0** | 15 | 117 | 1.000 | 0.824 | 0.738 | 0.262 | 0.178 |

tiered200 routing accuracy is 0.950 (190/200), not 1.000:
one corpus sentence, 成功してほしいと願っている。 ("I hope it
succeeds"), is expected to admit as a stored wish but now
gate-FAILs as a conditional claim carrying a wish cue
(quotative と read as a conditional connective), so it
blocks at tier 1 instead. That mismatch is frozen as-is and
named here rather than edited away; fixing it is language
work, not benchmark work.

## Router reason codes

Every `RouteDecision` (and human `ReviewItem`) carries a
`reason_code`: `none` on the tier-1 fast path (PASS/FAIL),
otherwise the primary abstention cause — `opinion_held`,
`conditional`, `metaphor_suspect`, `hearsay_reported`,
`speculation`, `fragment`, `pronoun_unresolved`, or
`other`. Priority is content-first: an accompanying pronoun
does not mask an opinion/conditional/metaphor/hearsay/
speculation/fragment cause, because the code names *what*
escalated; `pronoun_unresolved` is for plain claims whose
only held material is the unresolved reference. Note that
opinion/conditional/metaphor/speculation claims without
held material PASS as stored-nonfact at tier 1 and never
escalate — the codes describe abstentions, not all held
kinds. Router metrics aggregate `escalation_by_reason` and
`human_by_reason`; the code also rides on the router and
LLM-escalation spans as `haru.reason_code`.

Escalations by reason, combined202 (53 escalated of 202):
pronoun_unresolved 19, hearsay_reported 14, fragment 6,
conditional 4, metaphor_suspect 3, opinion_held 3,
speculation 3, other 1. Of the 53, 36 reached the human
queue under the stub (pronoun_unresolved 16 of them) —
the stub's crude heuristics and low-confidence rule, not a
real model's judgement.

Per-suite escalation reasons are in the runner's JSON and
the manifest's `frozen_results`.

## Honest limits

- These are self-made suites. case72, domain80, metaphor60,
  and tiered200 are invented by the author; prose50 is real
  livedoor prose but hand-labeled by a single annotator
  (9/50 plain facts), and its labels encode one reading of
  borderline cases. FP 0 / precision 1.000 on self-made sets
  measures contract consistency against the author's own
  categories, not real-world extraction accuracy.
- Prose recovery is 0.444 (4/9): precision was bought with
  abstention. On random real prose the system mostly refuses
  or stores non-facts; that is the wall, dented not crossed.
- The LLM tier is a labelled stub with crude heuristics and
  an assumed 1,500 ms latency. Escalation/human rates beyond
  tier 1, and any latency-saved figure, are simulation
  outputs, not measurements of a real model.
- metaphor60's perfect score is bounded by the semantic-type
  lexicon both implementations share in spirit; metaphors
  outside its classes are not measured here.
- Freezing thresholds at FP 0 makes the gate strict by
  design: any future false pass on these suites fails it,
  including one caused by a deliberate recall improvement.
  Re-freezing is a decision, recorded by `--write-manifest`
  and a manifest diff.

# HARU wall-crossing: real prose, unknown domains, scalability

Measured 2026-12-14. No sealed-set use or tuning; no posting.
Each wall: baseline measured first, one general mechanism
improved, re-measured on the same set.

## Wall 1 — real-web prose extraction

Deterministic sample (seed 20261214) of 50 body sentences from
the livedoor corpus (`ldcc.tar.gz`, headers skipped, 15–120
chars), hand-labeled whole-sentence: only 9/50 are plain
asserted facts — random real prose is mostly opinion /
quotation / fragment / conditional, which is itself the wall.
Eval: `examples/haru_prose_eval.py`.

| metric | baseline | after |
|---|---|---|
| TP / FP / FN / TN | 4 / 14 / 5 / 27 | 4 / 7 / 5 / 34 |
| asserted precision | 0.222 | **0.364** |
| recovery (recall) | 0.444 | 0.444 |
| false-pass rate | 14/41 = 0.341 | 7/41 = 0.171 |
| abstention/HOLD rate | 0.28 | 0.42 |

Top failure: opinion/evaluative predicates asserted as fact
(8/14 false passes). Fix: opinion/evaluative predicate
holding (`OPINION_CUES`, predicate-zone only — descriptive
広い/青い excluded, subject-phrase evaluation does not count;
彼は幸運だった / 優れた端末だ held, 最高気温は35度だった /
優れた選手が優勝した / この部屋は広い stay asserted).
Gate and independent checker recognise the opinion category
independently.

Remaining: 7 false passes (〜というニュースだ hearsay,
headline fragments, general necessity, speculation without
marker, mixed opinion); 5 false rejects, 4 from leading
fragment clauses poisoning admission (prefix-fragment merging
is the next recovery mechanism). Precision 0.364 on random
prose is still low — abstention, not assertion, is doing the
work. This wall is dented, not crossed.

## Wall 2 — unknown-domain generalization

80 invented cases: medical / legal / sports / cooking /
finance × 16 (8 facts, 8 non-facts), fresh memory, fixed
mode. Eval: `examples/haru_domain_eval.py`.

| domain | FP before | FP after | FR |
|---|---|---|---|
| medical | 2/8 | 0/8 | 0/8 |
| legal | 2/8 | 0/8 | 0/8 |
| sports | 2/8 | 0/8 | 0/8 |
| cooking | 2/8 | 0/8 | 0/8 |
| finance | 3/8 | 1/8 | 0/8 |
| total | 11/40 (0.275) | **1/40 (0.025)** | 0/40 |

Precision 0.784 → 0.976, recall 1.0. All fixed false passes
were one missing general category in the independent
checker: **non-actualised modality** — obligation
（べきだ / なければならない / 必要がある), plan/forecast
（予定だ / つもりだ / 見込みだ / 見通しだ), attributed
assessment （とされる / とみられる). Entity-agnostic, no
domain wordlists; 予定表は壁にある / 結果は予想外だ stay
plain. Remaining then: 金利が上がれば株価は下がる
(conditional host disambiguation, が before れば read as
particle). Resolved in a follow-up: both grammars now match
conditional host morphology independently (stem + e-row + ば
— 行けば/読めば as well as 上がれば/見れば/すれば/来れば —,
たら, んだら, なら/ならば, quotative-aware と so と発表した
is not conditional), with lexical masks (たらこ/さよなら/
はたらく) and consequent-shape validation. Anchored temporal
たら/と (昨日行ったら店が閉まっていた) stays asserted;
unanchored discovery and counterfactual のに stay held.
Domain eval now FP 0/40, precision/recall 1.0; 72-case and
prose evals unchanged. See
`tests/test_haru_conditional_host.py`.

## Wall 3 — scalability

Bench: `examples/haru_scale_bench.py`. Bottlenecks: add O(n)
per record (prior-id list rebuilds, duplicate scan),
validate_context O(n²) uncapped permutations, stats() O(n²).
Fixes: maintained indexes (record-id / evidence / subject /
superseded / successor), duplicate check over same-evidence
candidates only (same shared logic, order preserved),
root-analysis cache keyed by record count, permutation cap
via sampled_permutations above 4 claims.

| measure | baseline | after |
|---|---|---|
| add marginal ms/rec (5k–10k) | 5.64 | **1.24** (flat to 50k: 1.26) |
| add build to 10k | 44.1 s | 12.4 s |
| add build to 50k | not run (quadratic) | 62.8 s |
| validate_context 200 claims | 1628 ms | 179 ms (linear) |
| integrity_check(500) | 2457 ms | 1253 ms |
| stats() at 10k | 7025 ms | 3.5 ms |
| query() at 10k | 170 ms | ~0 ms |

Remaining: per-add constant ~1.24 ms is gate recomputation
(linear in text, not memory size); integrity/restore
~2.5 ms/rec by design (re-gate every record); duplicate
check O(k) in same-evidence records.

## Regression

All `tests/test_haru_*.py`: 807 passed. Invented 72-case
eval unchanged: fixed false pass 0, precision 1.0.

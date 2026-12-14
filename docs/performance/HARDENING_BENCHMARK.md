# HARU Performance Hardening — Benchmark (Task 6)

Before/after measurements for the three hotspots from
`COMPLETE_STACK_BENCHMARK.md`: `validate_context` permutations,
`integrity_check`, and `HaruMemory.add` superlinearity.
Reproduce with `python3 examples/haru_perf_benchmark.py
[--reps N] [--profile]` (invented corpus: `猫{i}が庭にいた。`).

## Environment and honesty caveats

- Python 3.12.3, Linux x86_64, 4 CPUs, in-process, no network.
- Timings are `time.perf_counter` medians of 5 repetitions
  (add: median of 3 builds) on this machine.
- **Concurrent workers were running on the same machine**
  (load average 2.11 during the "before" run, ~0.76 during
  "after" runs), so wall-clock before/after deltas for
  `integrity_check` and `add` — which this task mostly did
  not change — are load noise, not improvements. They are
  reported as measured and labelled as such. The
  load-independent evidence is the operation counts
  (cProfile call counts from the same script).
- The mission's earlier quieter-machine numbers
  (`validate_context` 471 ms, `integrity_check` 1,048 ms,
  add 0.89 ms/rec at 500) are lower than both runs here;
  treat all wall clocks as order-of-magnitude.

## validate_context, 50 texts — optimized

| Measurement | Before | After |
|---|---:|---:|
| median, warm (same texts repeated) | 704.1 ms | 114.6 / 116.0 ms (2 runs) |
| median, cold (fresh distinct texts each rep) | 716.9 ms | 123.2 / 120.8 ms |
| decision | PASS | PASS |
| `analyze` calls per validation (cProfile) | 2,850 | 150 |
| `predicate_core` calls (cProfile) | 13,950 | 2,950 |
| `integrate` cumulative, profiled | 2.788 s | 0.048 s |

Why: the gate's order-invariance check re-integrates 53
permutations of 50 texts (identity/reversed/sorted/
reverse-sorted **plus 49 rotations** — its sample count
grows with n, it is not capped at 12), and every
re-integration used to re-run `analyze` + `organize` +
`predicate_core` suffix-stripping for every text. Now
`haru_context.integrate` memoises each text's contribution
(bounded LRU, 512 texts) and each claim's content key
(bounded LRU, 8,192 claims), so a permutation costs a merge
(measured: `integrate(50)` 16.6 ms cold → 0.31 ms warm).
"Cold" still benefits within one validation: the first of
the 54 integrations fills the cache, the other 53 merge.

Remaining cost is in the gate (not owned by this task):
`_context_signature` recomputes `normalized_claim_key` →
`predicate_core` for 55 × 50 claims (2,850 of the remaining
2,950 calls; ~0.24 s of the 0.40 s profiled total), and
`validate_structure` re-analyzes each of the 50 texts.
Proposed coordinator follow-ups, in expected-value order:

1. Gate: use `haru_context.check_order_invariance` /
   `sampled_permutations` (hard cap 12 permutations,
   exhaustive ≤ 4 texts) instead of the rotation set, and
   `haru_context.context_signature` (cached claim keys;
   also stricter — it includes contradiction time words,
   which the gate's current key omits). Measured standalone:
   `check_order_invariance(50)` 14.5 ms cold / 5.9 ms warm.
   Note: for duplicate texts the distinct-permutation count
   differs from the gate's current count; the "6
   permutations" gate test (3 distinct texts) is unaffected.
2. `haru_structure.predicate_core`: memoise on
   `(predicate, object, time_words)` — its only inputs.
   Benefits gate, memory, and reason everywhere.
3. Gate `validate_structure` / `validate_language_result`:
   accept a caller-recomputed expected result so trusted
   internal callers do not pay a second/third `analyze`.

### Order-invariance coverage trade-off (honest)

`check_order_invariance` is exhaustive over distinct
permutations for ≤ 4 texts and a deterministic sample above
that: identity, reversed, sorted, reverse-sorted, then
`random.Random(seed=0)` shuffles, de-duplicated, hard-capped
at `max_permutations=12` of n! orderings. A 12-of-50!
sample proves nothing by itself. The argument is structural
(module docstring of `haru_context`): per-text contributions
are position-independent, and integration combines them by
set union / multiset addition / key-grouped sorted
contradictions, so the signature is a function of the text
multiset. The sampled check is a regression guard against
implementation bugs in that merge, and the report object
states `exhaustive=False` so nobody mistakes it for proof.

### Cache trade-offs

- Retention: up to 512 source texts and 8,192 claims stay in
  process memory until LRU eviction or
  `clear_context_caches()`. For sensitive texts, clear after
  use; there is no disk persistence.
- Isolation: cached structures are never handed out;
  `integrate` copies the one mutable field
  (`claims_by_kind` dict) per call. Everything else shared
  is frozen/tuple. Pinned by test.
- Staleness: keys are exact text / exact frozen claim and
  `analyze`/`predicate_core` are deterministic, so hits are
  exact. Monkeypatching `analyze` after a text is cached
  will not affect that text until the cache is cleared
  (documented; tests clear in a fixture).

## integrity_check, 500 records — diagnosed, micro-optimized

| Measurement | Before | After |
|---|---:|---:|
| median | 2,388.4 ms (load 2.11) | 1,542.3 / 1,406.9 ms (load ~0.76) |
| result | ok | ok |

**The delta is load noise, not this task's doing.** The
ops-layer change removes exactly one redundant
`record_dependency_roots` recomputation (~3.6 ms at 500)
when the checkpoint round-trip is exact — in that case the
restored root inputs are identical by construction, so the
recomputation could only reproduce the original analysis;
it still runs whenever the round-trip is not exact. Both
branches are pinned by operation-count tests. The
`stats()` cross-check and the JSON round-trip are kept
(they verify things nothing else does).

Measured breakdown at 500 records (one run, total
1,620.6 ms): `validate_memory` 782.8 ms, `restore`
688.9 ms, `stats()` 20.4 ms, roots 4.0 + 3.6 ms, JSON
round-trip 2.8 ms, checkpoints ~1.6 ms. ~98% is gate/memory
re-gating every record: per record, `validate_memory`
analyzes the text, then `gate_observation` re-analyzes it
twice more (`validate_language_result`,
`validate_structure` + re-`organize`); `restore` repeats
the same pattern (4,000 `analyze` calls per
`integrity_check` at 500 records, cProfile). Both also
rebuild prior-evidence/record id lists per record (O(n²)
list building) and scan all prior records in
`expected_duplicate_of` per record. Fixes belong to the
gate/memory owners; see the `add` section — they are the
same root causes.

## HaruMemory.add scaling — diagnosed, not changed (memory-owned)

Median marginal ms/record per segment (3 builds):

| Segment | Before | After (no add-path change; load noise) |
|---|---:|---:|
| 0–100 | 1.399 | 1.205 / 1.458 |
| 100–500 | 1.397 | 1.373 / 1.509 |
| 500–1000 | 1.554 | 1.713 / 1.616 |

Superlinearity is real but mild at 1,000 (mission measured
2.57 ms/rec average over a 10,000-record build). Root
causes, all O(n) per add, all in `haru_memory` /
`haru_provenance` / `haru_gate` (not edited here):

1. `HaruMemory._gated_append` builds
   `prior_evidence_ids=[r.evidence_id for r in self._records]`
   and `prior_record_ids=[r.record_id for r in self._records]`
   on every add (`record_id` is an f-string property).
   `validate_provenance` only needs membership, and only
   when `own_evidence_id in derived_from`.
2. `HaruMemory._append` → `expected_duplicate_of` copies
   the prior list, rebuilds the superseded set, and scans
   every prior record on every add.
3. `_normalize_derived` scans all records per bare
   `ev:` parent (only when `derived_from` uses shorthand).
4. Constant factor: ~3 `analyze` + 2 `organize` per add
   (admission analysis plus gate recomputation in
   `validate_language_result` and `validate_structure`).

Proposed fix for the coordinator (memory/gate owners):
maintain incremental indexes in `HaruMemory` — append-only
`_prior_evidence_ids` / `_prior_record_ids` lists (or sets),
a `evidence_id -> [candidate records]` duplicate index, and
a maintained superseded set — and pass those to the gate /
duplicate check instead of rebuilding. That makes per-add
index work O(1) amortised (duplicate check O(candidates
with the same evidence id)) with identical semantics;
`validate_memory` and `restore` should likewise append to
prior-id lists incrementally instead of rebuilding per
record. Separately, `stats()` calls `self._superseded_ids()`
inside a per-record sum (O(n²) set rebuilds; hoist it) —
that is part of `integrity_check`'s 20 ms at 500.
Behaviour beyond 1,000 records was not re-measured here;
the mission's 10,000-record figure stands.

## Equivalence evidence

`tests/test_haru_performance.py` (29 tests) keeps the
pre-optimization pairwise contradiction detector and
re-analyzing `integrate` as reference implementations and
asserts exact equality on invented corpora (contradictions,
time separation, nominal predicates, duplicates, hearsay)
plus a 300-case seeded fuzz over claim/time-word
combinations and a 400×400 same-key case. Speed assertions
are operation counts: 50 texts + 12 permutations analyze
each text exactly once; `integrity_check` computes roots
once on exact round-trip and twice otherwise. No
wall-clock thresholds.

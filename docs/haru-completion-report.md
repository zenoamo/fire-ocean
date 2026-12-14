# HARU Completion Mission — Final Report (2026-12-14)

Local only. No commit, push, PR, release, or external upload.
Base: main `e9bc18c`, HARU files uncommitted. Version `0.1.0`
and `haru-language-v1` unchanged. `fire_ocean/version.py`
does not exist (spec mismatch finding; not invented).

## A. 実施概要

Audit: 3 parallel read-only audits (Memory/Gate/Provenance;
Language/Structure/Context/Reasoning; evaluation/docs/
demos/performance/repo hygiene), every finding reproduced
with probe scripts before fixing. Repairs in two stages by
file ownership (layers 1–3, then gate/memory/provenance),
regression tests first.

Changed (all HARU files were already untracked new files;
no tracked file modified):
- `fire_ocean/haru_language.py` (807 lines),
  `haru_structure.py` (362), `haru_context.py` (187),
  `haru_reason.py` (378): cue helpers with position limits,
  negation scope, lexical-ない handling, object in matching
  key, held-claim polarity, subject time-word protection,
  causal markers, multi-claim OUT_OF_MODEL, verify time
  compatibility.
- `fire_ocean/haru_gate.py` (2,233 lines),
  `haru_memory.py` (807), `haru_provenance.py` (619):
  full recomputation in gate, record-id `derived_from`,
  SCC/iterative dependency roots, correction semantics,
  strict provenance/checkpoint typing, claimless HOLD.
- `examples/haru_gate_demo.py`: missing `sys.path` insert
  fixed; all 4 demos run standalone.
- `docs/haru.md`: corrected mismatches, audit section.
New: `tests/test_haru_audit_fixes_layers.py` (41 tests),
`tests/test_haru_audit_fixes_gate.py` (89 tests), this
report. Deleted: none.

## B. 発見した問題

P0 (all reproduced):
1. Object missing from matching key — hypothesis
   「太郎は本を読んだ」 accepted on 新聞/雑誌 evidence.
2. Hearsay/speculation cues missing （って/みたいだ/ようだ/
   っぽい/かも/とのことだ/と言われている/恐れがある） —
   upgraded to asserted and accepted.
3. Gate did not recompute: claim omission, kind rename to
   "fact", span trimming to drop cues, fabricated pronoun
   resolution all PASSed `validate_language_result`;
   empty structure PASSed for held text; tampered memory
   records PASSed `validate_memory`.
4. `validate_verification` trusted declared
   counterevidence: omitting counterevidence made an
   accepted verdict PASS.
5. `derived_from` evidence-id expansion inflated roots:
   one derived record counted 2 verified roots, and gained
   roots retroactively when same-text records were added.

P1 (reproduced): negation scope （来ない人を待った →
negated, false counterevidence); lexical-ない polarity
flips （に違いない/危ない → negated); multi-claim
hypothesis silently evaluated on first claim; verify
ignored time; reported polarity always +1 (negated
hearsay duplicate-grouped with asserted positive);
subject time-word stripping destroying names （朝日→日）
causing false contradictions; causal gaps （によるものだ
accepted) and false positives （東京から来た
OUT_OF_MODEL); provenance type confusion
(`derived_from="ev:abc"` char-split into 6 roots,
`source_id=["X"]` accepted then `stats()` crashed, own
checkpoint unrestorable); verify node identity whole-text
(exact republication self-cycle, acceptance blocked);
cycle-memo order dependence in dependency roots;
correction branching, duplicate-target correction, and
same-text correction making evidence vanish from live
view; mutable provenance list retained by reference;
checkpoint type validation leaks (AttributeError/
TypeError, silent key dropping).

P2: claimless text admitted with verified root; stats
roots counted all records vs live view; deep derivation
chains RecursionError; gate exceptions on malformed
fields instead of FAIL; source_id whitespace variants as
distinct roots; evidence_id 64-bit truncation (theoretical
collision, unreproduced); validate_context O(n^2)-ish
(measured below); question/imperative/classical-negation
asserted; condition/pronoun cue false positives （たらこ/
さよなら/彼岸/それぞれ）.
P3: docs mismatches (file list, duplicate key, 開けた core,
gate sentence inversion, derived_from description,
verify conditions); gate demo import failure standalone;
`texts_processed` definition; baseline doc lacked
pass/version records; no CLI, no `__init__` HARU exports,
numpy required via package `__init__` despite stdlib-only
HARU modules.

## C. 自動修正結果

All P0/P1 above fixed with regression tests (130 new
tests; layers file 30/38 failing before fix, gate file
60 failing before fix). Key design decisions: object
None matches only None (no wildcard); multi-claim
hypothesis OUT_OF_MODEL; verify time compatibility =
identical time words or both timeless; conditional/
uncertain polarity -1/0, reported ±1; gate recomputes
analyze/organize/support-counter-held and requires exact
match (kind whitelist + subclass type); `derived_from`
record-id based, ambiguous bare evidence id → single
unverified placeholder, never expands; SCC + iterative
roots (1,600-deep chain OK, order-invariant on random
graphs); correcting superseded/duplicate records refused,
same-text same-source correction refused as no-op,
superseded text re-added revives as live record;
Provenance validated/normalized at construction
(bare-string derived_from rejected, lists copied);
checkpoint restore strict (unknown keys, bool/float
sequence, wrong types → ValueError, atomic); claimless
text gate-HELD; malformed gate inputs FAIL, not raise.
Existing tests changed: 4 tests whose observations were
timed while hypothesis was timeless (encoded the
time-ignoring bug) — observation sentences replaced,
intent preserved. No test deleted or weakened.

## D. テスト結果

- Baseline (pre-mission, measured): 342 passed.
- After layers fixes: HARU 181 passed.
- Final: HARU 270 passed; full suite **472 passed**
  (90.86s). 342 + 41 + 89 = 472, no deletions.
- Gate decision semantics PASS/FAIL/HOLD/UNVERIFIED/NA
  with FAIL>HOLD>UNVERIFIED>PASS verified by adversarial
  tests incl. tampered omission/rename/trim/counter-
  evidence omission now FAIL; unspecified independence
  UNVERIFIED, never PASS.

## E. 評価結果

No dev/holdout separation exists. HARU tests are
same-author invented sentences (auditor counted 66
distinct quoted sentences, top 3 = 55% of occurrences);
tests assert implementation cue strings in places, and
gate shares cue definitions with the language layer, so
cue-dictionary blind spots are shared (mitigated by
recomputation, not eliminated). No independent annotation.
Sealed held-out set: not in repo, not run, not claimed.
No evaluation hashes exist to verify. Contract/rule
evidence only; natural-text accuracy unmeasured.

## F. 性能

Measured 2026-12-14, Python 3.12.3, shared CPU
(best-effort, treat as order-of-magnitude):
- Memory add (clean, distinct sources): 10→9.2ms,
  50→35.4ms, 100→69.7ms, 500→375.3ms (~0.7ms/add).
- Checkpoint size: 2,411B @10; 12,051B @50; 24,101B
  @100; 122,101B @500 (~244B/record).
- @500: query 3.95ms, contradictions 13.89ms,
  stats 15.27ms.
- Correction chain x100: 76.9ms.
- integrate 20→2.6ms, 50→6.2ms; validate_context
  20→77.6ms, 50→396.0ms (permutation spot-check cost;
  known P2, bounded sampling).
Estimated (not measured): add cost grows with linear
duplicate/root scans; 5,000-record memory not measured.
No scale beyond the above is claimed.

## G. 未解決事項

- Cue grammar remains closed: unregistered lexical-ない
  held safely; 朝開いた-type adverbial time undetected;
  paraphrase/synonym merging not implemented (by design);
  predicate-core surface heuristic can over-merge.
- `source_id` self-declared; checkpoint has no signature/
  authenticity (internal consistency + gate contracts
  only). Mimicry boundary remains.
- Old checkpoints with branching/duplicate-target
  corrections now refuse restore (intentional strictness).
- evidence_id 64-bit truncation collision handling
  theoretical only.
- validate_context cost at large n; memory linear scans.
- No CLI, no `__init__` exports, `version.py` absent,
  numpy needed via package init — packaging decisions for
  the user, not silently changed.
- Independent evaluation and sealed held-out: not done,
  cannot be completed by this mission alone.

## H. リリース準備判定

**READY WITH LIMITATIONS** — P0 = 0, P1 = 0 after repair
(all reproduced P0/P1 fixed and regression-tested);
full suite 472 passed; checkpoint integrity, admission
paths, API compatibility (within HARU's own surface)
verified. Limitations in G are research-stage limits,
explicitly documented, not hidden. Not READY for claims
of natural-language understanding or independent
evaluation.

## I. 実行していない操作

No commit, push, PR, release, GitHub Pages, remote
upload, history rewrite, or destructive operation.
Sealed held-out not run. All changes local in
`~/workspace/fire-ocean-haru-dev`.

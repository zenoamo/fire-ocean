# Provenance strengthening: downgrade-only independence analysis

Status: local implementation in `fire_ocean/haru_provenance.py`
(extensions only; existing `Provenance` / `dependency_roots`
APIs and behavior unchanged), tests in
`tests/test_haru_provenance_strength.py`, and wired into the
acceptance paths (`haru_reason.verify` +
`haru_gate.validate_verification`) with tests in
`tests/test_haru_hardening_wiring.py` — see
"Integration status".

## Problem

Dependency roots (`docs/haru.md`) count independence by
declared `source_id` and declared `derived_from`. That is
exact *if declarations are honest*, but a republication that
simply claims a fresh `source_id` ("Beta Wire" reposting
"Alpha News" verbatim, no `derived_from`) was counted as a
second independent root. `source_id` is self-declared; this
layer checks the declarations against the content, the
timing, and a source registry — and can only ever
**downgrade** a claimed independence, never upgrade one.
Registration, dissimilar text, and plausible timestamps are
never treated as proof that two sources are independent.

## API

```python
from fire_ocean.haru_provenance import (
    IndependenceRecord, Provenance, SourceRegistry,
    analyze_independence,
)

registry = SourceRegistry()
registry.register("X", first_seen=100,
                  declared_name="Alpha News",
                  declared_org="Alpha Media")
registry.register("Y", first_seen=200,
                  declared_name="Beta Wire",
                  declared_org="Beta Press")

report = analyze_independence(
    [IndependenceRecord("A", text_a,
                        Provenance(source_id="X"),
                        observed_at=1000),
     IndependenceRecord("B", text_b,          # near-duplicate
                        Provenance(source_id="Y"),
                        observed_at=2000)],
    registry=registry)

report.effective_roots      # {"suspicious:source:X+source:Y"}
report.effective_root_count # 1  (the pair counts once, flagged)
report.verified_roots       # set()
report.verified_root_count  # 0  (only unsuspicious roots count)
report.flags                # [possible_republication, similarity=...]
report.root_by_record       # per-record effective roots
report.declared_root_by_record  # pre-strengthening roots
report.to_dict()            # JSON-serializable
```

`analyze_independence(records, *, registry=None,
similarity_threshold=0.8, shingle_size=3,
min_fingerprint_chars=0, selected_record_ids=None)` accepts
`IndependenceRecord`s, `Observation`s / plain strings,
`ProvenanceNode`s (no text), stored-record duck types
(`record_id` / `evidence_id`+`sequence`, `source_text`,
`provenance`, optional `observed_at`/`timestamp`/
`recorded_at` — e.g. `HaruMemory` records), and
checkpoint-style dicts with the same keys. Input order is
record order, exactly as in `dependency_roots`, which
supplies the base (declared) roots over the full list;
`selected_record_ids` restricts which records are reported
and compared (unknown selected ids become unverified
`derived:<id>` placeholders, matching `dependency_roots`).

All timestamps are caller-supplied (epoch-style numbers or
ISO-8601-style strings; the two categories are never mixed
in one comparison — that raises `ValueError`). No wall
clock is read anywhere, so analysis is deterministic.

## Counting decision (the important part)

A suspicious pair of roots is **merged into one effective
root** labelled `suspicious:<root>+<root>` (transitively,
via union-find) **and contributes zero to
`verified_root_count`**. Only unsuspicious, untainted,
specified distinct roots count as verified.

So a suspicious pair alone: effective 1, verified 0. A
suspicious pair plus one genuinely independent source:
effective 2, verified 1. Acceptance logic that requires
≥2 *verified* roots therefore cannot be satisfied by a
copy plus one real source — the conservative reading,
chosen deliberately: the merged cluster's origin identity
is unverified (the two may share a common upstream source
neither declares), so it must not carry an acceptance.
`effective_root_count` remains available for reporting how
many distinct origins there plausibly are.

## What raises a flag

| Kind | Trigger | Effect |
|---|---|---|
| `possible_republication` | Different specified `source_id`s, shingle Jaccard ≥ threshold, both timestamps present and unequal | Roots merged + flagged; flag names earlier/later record and similarity |
| `near_duplicate_suspicion` | Same, but timestamps equal (`simultaneous`) or missing (`unknown`) | Roots merged + flagged |
| `shared_declared_identity` | Registry supplied; two source ids declare the same name or org (case-insensitive) and both claim a root | Roots merged + flagged |
| `unregistered_source` | Registry supplied; a root's source is absent from it | That root unverified (not merged) |
| `record_before_source_first_seen` | Record timestamp predates its source's registered `first_seen`, and the record claims that source's root | That root unverified |

Deliberate non-triggers:

- **Same source**: near-duplicates under one `source_id`
  already share one root; unchanged, no flag.
- **Unspecified source**: already unverified; a copy with
  no declared source must not taint the specified source it
  resembles (otherwise anyone could destroy a source's
  standing by reposting it anonymously).
- **Honestly declared derivation**: if both records'
  declared root sets are already identical (Y declares
  `derived_from` X), similarity is explained and adds no
  suspicion. Honesty is not punished.
- **Empty / punctuation-only text**: no fingerprint, no
  content suspicion.

## Source registry

`SourceRegistry.register(source_id, first_seen,
declared_name=None, declared_org=None)` records a declared
identity. `to_dict()` / `from_dict()` (aliases
`to_checkpoint()` / `from_checkpoint()`) round-trip through
JSON as `{"format": "haru-source-registry-v1", "sources":
[...sorted by source_id...]}`, so a registry can be stored
beside a memory checkpoint. Parsing is strict: unknown
keys, wrong format tag, duplicated `source_id`, or missing
`first_seen` raise `ValueError`; `None` means an empty
registry (old checkpoints).

Re-registering the same id is idempotent for the same
declaration: `first_seen` keeps the earliest supplied
value, a missing name/org may be filled in, and a
conflicting declared name/org raises instead of silently
overwriting — one id claiming two identities is exactly
the ambiguity the registry exists to surface.

Registration is a *declaration*, not authentication: the
registry dict carries no signature, and being registered
never makes a source verified. The registry only enables
the three registry-based downgrades above. Supplying a
registry is therefore opt-in strictness: with one, an
unregistered root source stops counting as verified;
without one, analysis is content/timing only.

## Fingerprint and threshold rationale

Normalization: NFKC + casefold, alphanumeric characters
only (whitespace/punctuation/symbols dropped), then
character 3-gram shingle sets; similarity is their Jaccard
index. Texts shorter than one shingle fingerprint as their
whole normalized form, so identical short text still
matches exactly. `content_fingerprint`,
`normalize_for_fingerprint`, and `shingle_jaccard` are
public for inspection.

Default threshold **0.8, inclusive**. Reasoning: a copy
with small edits stays high — changing one character in a
~50-character text disturbs at most 3 of ~48 shingles
(J ≈ 0.88); appending an attribution line of ~25% extra
length still gives J ≈ 0.8. Independent wording of the
same event shares topical vocabulary but not long character
runs, and lands far below (the invented paraphrase fixture
in the tests scores < 0.8 and is explicitly *not* flagged).
0.8 is a heuristic boundary between "copy with edits" and
"own words", not a measured optimum: it has not been
calibrated on a labelled corpus, and callers can move it
(`similarity_threshold`) or exempt very short phrases
(`min_fingerprint_chars`, default 0 = even identical short
text under two ids is suspicious).

## Limits (read before trusting a clean report)

- **Similarity is not proof of derivation.** Two sources
  can legitimately publish near-identical text: a shared
  press release, wire copy both are licensed to run, a
  standard formula, a short common phrase ("扉は開いた。").
  A flag means "independence unverified", not "copied";
  resolving it needs evidence outside this module.
- **Paraphrase evades it.** Rewriting, summarizing,
  translating, or reordering drops shingle similarity
  below threshold, and the pair keeps both roots. A clean
  report means "no near-duplicate detected", never
  "independent". This is the same mimicry boundary as
  before, narrowed, not closed.
- **Timestamps and identities are caller-supplied** and can
  lie. A backdated copy looks simultaneous or earlier; a
  fabricated registry authenticates nothing. Timing only
  orders suspicion; it never clears it.
- **Boilerplate inflates similarity** (shared headers,
  disclaimers, templates), and set-based Jaccard ignores
  repetition and long-range order. Long documents with a
  copied core plus large original additions can also fall
  below threshold.
- **Cost**: pairwise comparison is O(n²) worst case
  (candidate pairs are pruned to records sharing a
  shingle, which helps when texts are diverse). No
  MinHash/LSH indexing; very large record sets need
  chunking by the caller.
- **Duplicate record ids**: per-instance roots are exact
  for non-derived records (identical text under X and Y
  sharing one id is still compared and merged); derived
  records sharing an id use the merged root entry, as in
  `dependency_roots`. Unique record ids (the stored-record
  contract) avoid the question.

## Integration status

Wired into acceptance (2026-12-14 hardening wiring):
`haru_reason.verify` and the gate's
`validate_verification` independence recomputation both run
`analyze_independence` over the observation texts +
provenance (selected = supporting records) and count only
its `verified_roots`. Consequences:

- A near-duplicate (or identical) supporting text under a
  different `source_id` without declared derivation
  contributes **zero** verified roots and lands in
  `unverified_support_ids`; it cannot satisfy the >=2
  independent-roots acceptance bar, alone or beside one
  genuinely distinct source. The verdict's
  `acceptance_reason` / inference path name the suspicion
  (flag kind + similarity); suspicion is UNVERIFIED
  independence, not proof of copying.
- Genuinely distinct texts keep their declared roots
  (distinct X + Y still accepts, gate PASS); honestly
  declared `derived_from` still collapses to one verified
  root with no suspicion; unspecified provenance is still
  UNVERIFIED and counts zero.
- The gate recomputes the same strengthening from texts +
  provenance rather than trusting the verdict: an honest
  suspicious-support verdict is gate UNVERIFIED
  (`independence_accounting`), and a forged
  accepted/count/roots verdict on a suspicious pair FAILs.
- No `SourceRegistry` is supplied on these paths (verify /
  gate take no registry argument), so registry-based
  downgrades remain opt-in for direct
  `analyze_independence` callers.
- Not wired: `HaruMemory.stats()` root counts and
  `validate_memory`'s provenance summary still report
  declared dependency roots (`record_dependency_roots`);
  they are descriptive counts, not acceptance decisions.
  Identical short claim text from two source ids (e.g.
  「扉は開いた。」from X and Z) is now suspicious by the
  default `min_fingerprint_chars=0` reading above, where
  declared-root counting previously accepted it.

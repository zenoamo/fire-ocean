# HARU Complete Stack — Benchmark

Measured performance of the HARU stack in this working tree
(2026-12-14, version `0.1.0`, `haru-language-v1`). Every number in
this document is **measured**; there are no estimates and no
extrapolations. Where behaviour beyond the measured range is unknown,
it says so.

## Environment

- Python 3.12.3, Linux x86_64, 4 CPUs.
- In-process library measurements; no network, no server.
- Timings are wall-clock on this machine and will differ elsewhere;
  treat them as order-of-magnitude and scaling-shape evidence, not as
  guarantees.

## Admission cost vs memory size

Per-record cost of gated admission (`HaruMemory.add`, which runs
analyze → organize → gate → append) as the store grows:

| Records in store | ms / record | Basis |
|---:|---:|---|
| 10 | 0.88 | measured |
| 100 | 0.86 | measured |
| 500 | 0.89 | measured |
| 1,000 | 1.00 | measured |
| 10,000 | 2.57 | measured (25.68 s total for 10,000 records) |

Reading: flat at ~0.9 ms/record through 500 records, slight rise at
1,000, and clearly **superlinear by 10,000** (2.57 ms/record average
over the run). This is the expected shape for the design: duplicate
detection, root computation, query, and contradiction checks are
linear scans, so per-add cost grows with store size. The 10,000
figure is a measured total, not an extrapolation from smaller sizes.
Behaviour beyond 10,000 records is **unmeasured**; the L12 default
`max_records=10000` cap (enforced via the L11 facade) sits at the top
of the measured range.

Knowledge-base ingestion (L7 `KnowledgeBase.ingest`, a view/admission
layer over the same gated memory) measured **similar** to direct
memory admission at comparable sizes — it adds no storage and no
second gate pass, so no separate table is warranted.

## Checkpoint size

| Records | Checkpoint size (UTF-8 bytes) | Basis |
|---:|---:|---|
| 500 | 132,111 | measured |
| 1,000 | 264,511 | measured |

Checkpoint size is linear in record count (~264 bytes/record at these
sizes, for the benchmark's record shape). Real records with longer
source text or more claims will be larger per record; the linearity,
not the constant, is the design property.

## Operation latency at 500 records

Measured against a 500-record store:

| Operation | Latency | Basis |
|---|---:|---|
| `query` | 3.1 ms | measured |
| `verify` (hypothesis vs stored observations) | 48.1 ms | measured |
| `explain` | 64.4 ms | measured |
| `integrity_check` (whole-memory gate + checkpoint round-trip + root recomputation) | 1,048 ms, result ok | measured |

`integrity_check` is deliberately exhaustive — it re-gates every
record and round-trips the full checkpoint — so ~1 s at 500 records
is the cost of the guarantee, and it should be treated as a
maintenance/backup-time operation, not a per-request one. Backup
refuses to write state that fails it (see design doc, L12).

## Gate context validation

| Operation | Latency | Result |
|---|---:|---|
| `validate_context`, 50 texts | 471 ms median | PASS |

Order-invariance checking is permutation-based (all permutations up
to 4 texts, deterministic sample above, count reported), which makes
large-context validation the known gate hot spot. The 471 ms median
at 50 texts is consistent with the completion mission's earlier
measurements (20 texts ≈ 78 ms, 50 ≈ 396 ms); sampling bounds the
cost, but it grows with context size and is the first place to look
if gate latency matters.

## Baseline comparison

No regression against the pre-mission baseline was observed: the
layers that existed before this mission (L1–L6) behave at the same
cost as previously measured (e.g. ~0.7–0.9 ms/add at 500 records;
`validate_context` at 50 texts in the same few-hundred-ms band), and
the new layers add cost only when called. The full test suite (677
tests) runs in 92.50 s; see
`docs/testing/COMPLETE_STACK_TEST_REPORT.md`.

## Hotspots

1. **`validate_context` permutations** — order-invariance sampling;
   471 ms median at 50 texts. Bounded, but the dominant gate cost.
2. **`integrity_check`** — whole-memory re-gating plus checkpoint
   round-trip; 1,048 ms at 500 records, linear-or-worse in store
   size. Maintenance-time operation.
3. **Admission superlinearity at 10,000 records** — linear scans
   (duplicate/root/query/contradiction) make per-add cost grow with
   store size; 2.57 ms/record average measured over a 10,000-record
   run (25.68 s total). No indexing exists; adding any would be new
   work, and behaviour past the 10,000-record default cap is
   unmeasured.

## Measured vs estimated

| Claim | Status |
|---|---|
| Admission ms/record at 10 / 100 / 500 / 1,000 | measured |
| 10,000-record admission (25.68 s, 2.57 ms/record) | measured |
| Knowledge-base ingest similar to memory admission | measured |
| Checkpoint bytes at 500 / 1,000 records | measured |
| query / verify / explain / integrity_check at 500 records | measured |
| `validate_context` 50 texts, 471 ms median, PASS | measured |
| No regression vs pre-mission baseline | measured comparison |
| Anything beyond 10,000 records | **unmeasured — not estimated** |
| Concurrent/multi-writer throughput | **unimplemented** (single-writer, in-process) |
| Latency on other hardware / Python versions | **unverified** |

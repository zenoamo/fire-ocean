# Ultra Seal (ウルトラシール)

Sealed-evaluation management layer, sibling to Ultra Manager.
Ultra Manager controls how a system runs; Ultra Seal controls how a
*sealed evaluation set* may be touched.

## Why

A held-out evaluation only measures generalization if the developers
cannot tune against it. Two leak channels break that:

1. **Direct inspection** — reading cases and fitting cues/rules to
   them. The score rises; the measurement dies.
2. **Adaptive overfitting** — even aggregate-only results leak
   information when queried repeatedly. Each "did it improve?" is a
   bit about the sealed set, and enough bits reconstruct it.

Ultra Seal addresses both with discipline made mechanical: hash
commitment, an evaluation budget, a tamper-evident access ledger,
and aggregate-only output.

## Levels

| Level | Mechanism | Status |
|---|---|---|
| Lv1 | Hash commitment: publish per-file + aggregate SHA-256 manifest before evaluating; substitution afterwards is detectable | **Implemented** |
| Lv2 | Encryption: sealed set stored encrypted in-repo, key supplied only at evaluation time | Roadmap |
| Lv3 | Access discipline: budgeted evaluations, hash-chained access/evaluation ledger, aggregate-only sanitized output | **Implemented** |
| Lv4 | Third-party custody: key/set held by someone else, opened only for evaluation | Roadmap (process, not code) |

## What is implemented (`fire_ocean/ultra_seal.py`)

- **Manifest** — `create_manifest(sealed_dir, seal_id)` produces JSON
  with relative paths, byte sizes, per-file SHA-256, an aggregate
  SHA-256, and a hash of the manifest itself. No content. Safe to
  publish. `verify_manifest` reports mismatched/missing/added
  relative paths only. Symlinks inside a sealed set are refused;
  `__pycache__`/`*.pyc` are excluded as build artifacts.
- **Ledger** — append-only JSONL, hash-chained (each entry carries
  the previous entry's hash). Editing, deleting, or reordering
  history breaks `Ledger.verify_chain()`. Two entry kinds:
  `evaluation` (consumes budget) and `access` (verifications and
  refused attempts).
- **Budget** — default 10 evaluation runs per seal. Exhaustion
  refuses with `BudgetExceeded` and logs the refusal. Raising the
  budget is a deliberate decision; the ledger makes it visible.
- **Aggregate-only runner** — `run_sealed_evaluation` verifies the
  ledger chain, then the manifest (mismatch refuses before the
  evaluator runs; budget untouched), then the budget, then calls the
  evaluator. Once the evaluator has run, the run consumes budget
  even if it crashes or its output is rejected — access happened.
  Output must pass `sanitize_aggregate`: numbers, booleans, short
  category labels (≤24 chars, no sentence punctuation), bounded
  lists/nested dicts. Long strings and text fields are rejected.
- **Backfill** — `record_backfilled_evaluation` records an evaluation
  that predates Ultra Seal, marked `backfilled`, once per seal.

## Registered seal: HARU extraction held-out

- Manifest: `docs/ultra-seal-manifest.json`
  (seal `haru-extraction-heldout-v1`, 3 files, 5,953 bytes,
  aggregate SHA-256
  `ac7455ba6c445f9915e80ad50764023c9a0be8ea646934bb38daf67fd75fba3b`).
  Hashes only; the sealed set itself stays outside the repository.
- Ledger: `docs/ultra-seal-ledger.jsonl`. Run #1 is the HARU sealed
  evaluation of 2026-12-14, backfilled with its aggregate result
  (recovery 16/24, forbidden assertions 3, confident-error cases 2,
  gate PASS 8 / HOLD 4). It counts against the budget: at the
  default budget of 10, 9 runs remain.
- Note the ordering honestly: this manifest was created *after*
  run #1, so for that run it proves nothing about substitution.
  From now on, the published manifest + ledger constrain every
  subsequent run.

## What Ultra Seal does NOT do

- **Not encryption.** Anyone with filesystem access to the sealed
  directory can read it. Ultra Seal makes access through the
  evaluation path visible and countable; it is not a vault (Lv2/Lv4
  would be).
- **Not proof of non-inspection.** The ledger records evaluations
  run through Ultra Seal. Reading files outside it leaves no entry.
  The seal is discipline plus evidence, not surveillance.
- **Manifest proves non-substitution only if published before
  evaluation.** A manifest created afterwards commits to whatever
  the set is at creation time.
- **Sanitization is not a proof.** A determined evaluator could
  encode information in numbers. That is why output discipline is
  paired with a budget and a ledger, not used alone.
- **Budget numbers are policy, not theory.** 10 is a default chosen
  for a personal research set; the right budget depends on set size
  and how much each aggregate reveals.

## How to run

```bash
# Demo with a synthetic dummy sealed set
python examples/ultra_seal_demo.py

# Create / verify a manifest
python -m fire_ocean.ultra_seal manifest <sealed_dir> --seal-id my-seal-v1 --out manifest.json
python -m fire_ocean.ultra_seal verify manifest.json <sealed_dir> --ledger ledger.jsonl

# Verify a ledger hash chain
python -m fire_ocean.ultra_seal chain docs/ultra-seal-ledger.jsonl
```

Programmatic evaluation:

```python
from fire_ocean.ultra_seal import load_manifest, run_sealed_evaluation

result = run_sealed_evaluation(
    sealed_dir, evaluator_fn,
    manifest=load_manifest("docs/ultra-seal-manifest.json"),
    ledger_path="docs/ultra-seal-ledger.jsonl",
    budget=10, evaluator_label="haru-sealed-eval")
print(result["run_index"], result["aggregate"],
      result["budget_remaining"])
```

Tests (synthetic dummy sets only): `tests/test_ultra_seal.py`.

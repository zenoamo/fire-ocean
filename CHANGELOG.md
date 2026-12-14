# Changelog

All notable changes to Fire Ocean. Dates are JST.

## [0.1.0] - 2026-12-14

First complete-product release. Research prototype, not AGI, not a
production system.

### Fire Ocean core
- RCS relation graph + RCRC reversible reservoir substrate
  (exact bit-for-bit rewind given entropy tape and inputs).
- Stages 2-7: trajectory matching, autonomous cycle, structural
  evolution, grounded QA with abstention, minimal-prior ablation,
  unknown-term web cycle over real multi-source search
  (Wikipedia/Wikidata/Wiktionary/DuckDuckGo; Google CSE optional).
- OKU measurement layer (sparse 262,144 total reservoir nodes on
  CPU, exact reversal in all completed cases) and Ultra Manager
  control plane (proposal-only by default).

### HARU v0.1 (knowledge structuring, zero learned parameters)
- 12 layers + validation gate (PASS/FAIL/HOLD/UNVERIFIED/NA) +
  independent checker with no shared imports + provenance by
  dependency roots + Ultra Seal (hash manifest + evaluation
  budget ledger).
- Tiered router: fast gate decisions, HOLD escalation, human queue.
- Reverse model: claim -> supporting/refuting candidates,
  HOLD -> missing-info analysis -> budgeted search plan; search
  results re-enter through the gate, never bypass it.
- Conversation: teach facts, hold hearsay/conditional/wish,
  answer from memory with provenance, correct with history,
  abstain on unknown.
- Zero-weight declaration with regression audit:
  learned parameters 0, stdlib only, deterministic.
- Frozen benchmark v1: all suites FP 0, precision 1.000
  (self-made suites; prose recovery 0.444, abstention doing work).
- Optional Sentry agent tracing (`pip install -e ".[sentry]"`).

### Packaging
- `fire-ocean` and `haru` console scripts; `fire_ocean.__version__`.
- Python >=3.10 (CI 3.10-3.13), numpy-only default install,
  GPL-3.0-only.

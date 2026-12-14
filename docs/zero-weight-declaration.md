# Zero-Weight Declaration / 重みゼロ宣言

**宣言: パラメータ（重み）は一切使わない。重みゼロ。**
**No learned parameters. Zero weights.**

Demo: `python examples/zero_weight_demo.py`
Audit: `fire_ocean/haru_zero_weight.py`, gated by
`tests/test_haru_zero_weight.py`.

## What was audited (2026-12-14)

| check | result |
|---|---:|
| HARU modules scanned (`fire_ocean/haru_*.py`) | 22 modules, ~17.7k lines |
| imports | Python standard library only (+ optional lazy `sentry_sdk` for observability) |
| ML frameworks (torch/sklearn/transformers/numpy/…) | none |
| model files (`.pt/.onnx/.safetensors/.pkl/.gguf/…`) in repo | none |
| parameter-loading calls (`torch.load`, `from_pretrained`, …) | none |
| **learned parameters** | **0** |
| determinism | same 13 cases × 100 runs → 1 unique output SHA-256 |
| network / API calls in demo | none |

## What zero-weight means

Every HARU decision — claim kind, gate PASS/FAIL/HOLD,
independent check, routing tier — is computed by deterministic
rules over the input text and explicit state. There is no
training run, no checkpoint, no embedding table, and no
gradient anywhere in the decision path. The same input always
produces the same output, on any machine, forever, until a
human commits a rule change.

## What it does NOT mean (honest scope)

Zero *learned* parameters is not zero prior, and not zero
knowledge:

- **Cue lexicons are human prior.** ~6.2k string constants
  (hearsay cues, modality markers, opinion predicates,
  metaphor category words, …) are knowledge a human wrote
  down. The difference from weights is that this prior is
  readable, diffable, and attributable by line number —
  not that it doesn't exist.
- **Hand-set numeric constants exist** (~620 numeric literals,
  mostly indices/limits; a few named thresholds such as the
  0.8 near-duplicate similarity threshold). None were fitted
  to data by an optimizer; each is a named constant a reviewer
  can challenge.
- **Coverage is bounded by the rules.** What the lexicons
  don't cover, HARU abstains on (HOLD → LLM/human escalation)
  instead of interpolating. Zero-weight buys auditability at
  the price of generality; the tiered router exists precisely
  because of that price.
- The optional LLM escalation tier, when a real model is
  plugged in, obviously has weights — but it is outside the
  HARU core, labelled, budgeted, and its assertions still
  cannot enter memory without passing the zero-weight gate.

## Why it matters

- **Auditability**: a wrong decision points at a rule and a
  line, not at a weight matrix. The independent checker is a
  second human implementation, so disagreement is meaningful.
- **Reproducibility**: no seed, no hardware nondeterminism,
  no version drift in a checkpoint. Output hash is stable.
- **No training-data leakage**: nothing was trained, so no
  memorized text can leak into decisions; sealed evaluation
  sets cannot contaminate a model that doesn't exist.
- **Authority stays small**: intelligence (candidate
  generation, LLM escalation) may grow; the authority to
  admit facts stays in a zero-weight, inspectable kernel.

## Comparison

| | HARU core | typical LLM agent |
|---|---:|---:|
| learned parameters | **0** | 10^8–10^12 |
| model files | none | GB-scale checkpoints |
| decision latency | ~3 ms | ~1–6 s |
| determinism | exact, hash-stable | sampling / version dependent |
| prior | readable lexicons in source | compressed in weights |
| failure attribution | rule + line number | statistical |
| generality | bounded, abstains outside | broad, interpolates |

---
title: My Agent Believed a Rumor. Sentry Traces Showed Exactly Where — and What the Fix Costs
published: false
tags: sentrychallenge, ai, python, opensource
---

*This is a submission for the Sentry Agent Tracing Challenge.*

## The bug in one trace

A hearsay sentence — "明日は雨だとの噂だ" ("rumor has it it
will rain tomorrow") — entered my agent's memory as fact.

The agent is HARU, a knowledge-structuring stack whose whole
job is refusing to turn hearsay, conditions, and speculation
into facts. Its audit pipeline runs one observation through
language analysis (model call), structure organization, a
recomputing validation gate, memory admission, and hypothesis
verification. The gate recomputed the analysis — with the same
code that produced it. It agreed with itself. False PASS.

I instrumented every step as a Sentry span
(`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`)
and made the bug reproducible in two modes:

```bash
python examples/haru_sentry_tracing_demo.py --mode before --extended --conversation --runs 5
python examples/haru_sentry_tracing_demo.py --mode fixed  --extended --conversation --runs 5
```

`before` is the pre-fix agent (environment
`sentry-challenge-before` in Sentry); `fixed` adds an
independent checker — a second implementation written from
the specification, sharing no imports with the language
layer (environment `sentry-challenge-fixed`). Legacy
admission in `before` mode is simulated into a plain list
sink, labelled `haru.legacy_simulated=true`: the real memory
has no ungated append, and I was not going to add one for a
demo.

## What the traces proved

Same 9 scenarios, both modes, 5 runs each sent to Sentry
(60 agent runs per mode, plus a 3-turn conversation session
per run, grouped by `gen_ai.conversation.id` — teach from
source A, teach from independent source B and verify, then a
correction that supersedes A's record while preserving it in
history).

| scenario | kind | before | fixed |
|---|---|---|---|
| clean fact | asserted | fact | fact |
| hearsay rumor | asserted | **fact (bug)** | **blocked** |
| conditional | conditional | stored-nonfact | stored-nonfact |
| wish | uncertain | stored-nonfact | stored-nonfact |
| speculation | uncertain | stored-nonfact | stored-nonfact |
| fiction | uncertain | stored-nonfact | stored-nonfact |
| negation | negated | held | held |
| quotation | reported | held | held |
| metaphor | asserted | held | held |

"Stored-nonfact" claims keep their kind and are never
promoted to graph facts; "held" is abstention — the agent
would rather say nothing than be confidently wrong. In the
`before` trace the hearsay run has no checker span at all and
`memory admit` shows `admitted=true`. In the `fixed` trace
the gate span carries
`gate_without_independent_checker=PASS` right next to the
independent-checker span in error state
(`independent_decision=FAIL`,
`failed_checks=independent_held_cues`), and admission shows
`admitted=false`. The failure mode and the fix are both
visible in one waterfall each.

![hearsay-false-pass trace waterfall](trace-waterfall.png)

## Performance: what safety costs

Local benchmark, 20 repeats × 9 scenarios = 180 runs per
mode (`--benchmark 20`, no Sentry traffic):

| metric | before | fixed |
|---|---:|---:|
| outcome accuracy | 88.9% | **100%** |
| false-fact admissions | 20 / 180 | **0 / 180** |
| mean run latency | 1.30 ms | 2.64 ms |
| p95 run latency | 1.42 ms | 2.97 ms |

Fixed-mode step latencies (mean / p95, n=180): language
analyze 0.14 / 0.17 ms, organize 0.03 / 0.06 ms, validation
gate 0.99 / 1.10 ms, independent checker 0.21 / 0.24 ms,
memory admit 1.19 / 1.38 ms.

Two honest readings from the traces:

1. **The checker is cheap; recompute is not.** The
   independent checker is 0.21 ms — about 8% of a fixed run.
   The expensive part is that the gate and the admission step
   both recompute everything: together 82.6% of run latency.
   The traces exposed a duplicate-work candidate — the
   standalone gate observation plus the admission re-gate —
   worth ~0.99 ms (~37% of a run) if merged. I kept both
   spans for this submission because the gate span is where
   the false PASS is visible; the optimization is measured,
   named, and deliberately not taken yet.
2. **Safety roughly doubles latency here** (1.30 → 2.64 ms
   mean). At this scale that is nothing; the point is the
   trace tells me the price exactly instead of me guessing.

![Sentry Agents traces with token totals](agents-dashboard.png)

## Tokens, honestly

HARU's cue grammar makes no API calls, so there are no real
model tokens to report. Token usage on the `gen_ai.chat`
spans is estimated from text length and labelled
`haru.tokens_estimated=true` on every span. I would rather
show a labelled estimate than fabricated API tokens. Span
attributes carry counts, kinds, and decisions only — never
source text — so private or sealed text cannot leak into a
trace backend.

One instrumentation lesson the dashboard taught me: with
sentry-sdk 2.x, token attributes set via `set_data` never
reached Agent Tracing aggregation (Total Tokens stayed 0
while runs and tool calls counted fine). The fix was
sentry-sdk 3.x span attributes (`gen_ai.usage.input_tokens`
etc. via `set_attributes`). The trace data was there; the
shape was wrong.

## Limitations

- 9 invented scenarios, written by me; this measures the
  pipeline's contract, not real-world extraction accuracy.
- The independent checker shares the *specification* with
  the main grammar, so spec-level blind spots are shared.
- No live LLM: the "model call" is a deterministic cue
  grammar, and tokens are estimates (labelled as such).
- `before`-mode admission is a labelled simulation into a
  list sink, by design.

## Demo

Working code: [zenoamo/fire-ocean](https://github.com/zenoamo/fire-ocean)
(`fire_ocean/haru_trace.py`, demo in
`examples/haru_sentry_tracing_demo.py`). It runs with no
account against a local span sink, and sends traces to Sentry
when `SENTRY_DSN` is set. Reproduce the before/after traces
with the two commands at the top; filter the Agents
dashboard by environment to compare.

REVERCA is a human research team; AI assistants are tools, not
members. Collaborators welcome:
[REVERCA on GitHub](https://github.com/reverca)

*AI assistance was used in drafting this article; the design,
measurements, and final text are the author's.*

---
title: Tracing an Audit Agent That Catches Its Own False PASS
published: false
tags: sentrychallenge, ai, python, opensource
---

*This is a submission for the Sentry Agent Tracing Challenge.*

## The agent

HARU is a knowledge-structuring stack whose job is to refuse to
turn hearsay, conditions, and speculation into facts. The audit
agent runs one observation through: language analysis (model
call), structure organization, a recomputing validation gate, an
independent checker written from the spec with no shared code,
memory admission, and hypothesis verification. Each step is a
Sentry span: `gen_ai.invoke_agent` transaction, `gen_ai.chat`
for analysis, `gen_ai.execute_tool` for the tools.

Token usage is estimated from text length and labelled as such
(`haru.tokens_estimated=true` on every model-call span) —
HARU's cue grammar makes no API calls, and I would rather show
an honest estimate than fabricated API tokens. Per demo run the
three scenarios estimate 14 input / 12 output / 26 total tokens.
Span attributes carry counts and decisions only, never source
text.

## How it performs

In Sentry (org `reverca`, project `haru-audit-agent`) the
dashboard showed 24 Agent Runs and 112 Tool Calls after several
demo runs. Each combined demo trace carries 3 LLM Calls, 13 Tool
Calls, and 26 estimated tokens (14 input / 12 output). Measured
locally (warm, per run):

| step | latency |
|---|---:|
| language analyze (model call) | ~0.15 ms |
| structure organize | ~0.03 ms |
| validation gate | ~1.0 ms |
| independent checker | ~0.25 ms |
| memory admit | ~1.1 ms |
| whole agent run | ~2.6 ms |

The gate dominates: it recomputes everything instead of
trusting upstream layers. That is the point.

![Sentry Agents traces with token totals](agents-dashboard.png)

## What went wrong

A hearsay sentence — "明日は雨だとの噂だ" ("rumor has it it
will rain tomorrow") — was asserted by the main grammar. The
gate recomputed with the same code, so it agreed with itself:
a false PASS, and the rumor would have entered memory as fact.

The trace makes the failure mode visible in one glance: the
gate span carries `gate_without_independent_checker=PASS`
right next to the independent checker span in error state with
`independent_decision=FAIL` and
`failed_checks=independent_held_cues`.

![hearsay-false-pass trace waterfall](trace-waterfall.png)

That waterfall is the real trace. The `hearsay-false-pass` run
inside it took 3.71 ms: `gen_ai.chat` 0.21 ms, organize 0.06 ms,
validation gate 1.17 ms, independent checker 0.26 ms, memory
admit 1.21 ms.

## How I fixed it

A gate that recomputes with the same code cannot catch
systematic errors, so the checker is a second implementation
written from the specification, sharing no imports with the
language layer. Disagreement blocks admission: in the trace,
`memory admit` shows `admitted=False` and the record count
does not move. A third scenario (held modality) shows the
HOLD path — abstention instead of confident error.

## Demo

Working code: [zenoamo/fire-ocean](https://github.com/zenoamo/fire-ocean)
(`fire_ocean/haru_trace.py`, demo in
`examples/haru_sentry_tracing_demo.py`). It runs with no
account against a local span sink, and sends traces to Sentry
when `SENTRY_DSN` is set.

Run `examples/haru_sentry_tracing_demo.py` with `SENTRY_DSN`
set to reproduce the traces above.

REVERCA is a human research team; AI assistants are tools, not
members. Collaborators welcome:
[REVERCA on GitHub](https://github.com/reverca)

*AI assistance was used in drafting this article; the design,
measurements, and final text are the author's.*

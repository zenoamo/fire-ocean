# HARU Audit Agent × Sentry Agent Tracing

Sentry Agent Tracing Challenge entry (deadline Dec 27, 2026).
Traces a HARU audit-agent run so you can *see* where a false
PASS happens and how the independent checker catches it.

## What is traced

One agent run = one transaction (`gen_ai.invoke_agent`) with:

- `gen_ai.chat` — language analysis (model-call span; token
  usage is estimated from text length and labelled estimated,
  HARU's cue grammar makes no API calls)
- `gen_ai.execute_tool` — structure organize, validation gate,
  independent checker, memory admission, hypothesis verify

Span attributes carry counts, claim kinds, gate decisions, and
dependency-root counts only. Source text is never put on a
span.

Demo scenarios (invented sentences, no sealed content):
`clean-fact`, `hearsay-false-pass`, `held-modality`, plus an
extended 9-scenario set (`--extended`: conditional, wish,
speculation, fiction, negation, quotation, metaphor).

## Before / after modes

- `--mode before`: pre-fix agent, no independent checker;
  legacy admission simulated into a list sink (labelled
  `haru.legacy_simulated=true`, never into HaruMemory).
  Sentry environment `sentry-challenge-before`.
- `--mode fixed`: current agent with independent checker.
  Sentry environment `sentry-challenge-fixed`.
- `--conversation`: adds a 3-turn session (teach A, teach B +
  verify, correction) grouped by `gen_ai.conversation.id`.
- `--benchmark 20`: local latency/outcome stats, both modes,
  no Sentry traffic.

## Run locally (no account)

```bash
python examples/haru_sentry_tracing_demo.py --mode both --extended --conversation
```

Prints the trace tree and writes `examples/haru_trace_spans.json`.

## Send traces to Sentry

1. Create a Sentry account (https://sentry.io) and a Python
   project; copy its DSN.
2. Install the optional dependency:

   ```bash
   pip install -e ".[sentry]"
   ```

3. Run with the DSN:

   ```bash
   SENTRY_DSN=https://...@...ingest.sentry.io/... \
       python examples/haru_sentry_tracing_demo.py \
           --mode before --extended --conversation --runs 5
   SENTRY_DSN=https://...@...ingest.sentry.io/... \
       python examples/haru_sentry_tracing_demo.py \
           --mode fixed --extended --conversation --runs 5
   ```

4. Open the Sentry project → Traces / Agents view. Screenshot
   the three transactions, especially `hearsay-false-pass`
   where the `independent checker` span is in error state and
   `gate_without_independent_checker=PASS` sits next to
   `independent_decision=FAIL`.

The DSN is read from the environment only; never commit it.
Without a DSN (or without sentry-sdk) everything still runs
against the local span sink.

## Files

- `fire_ocean/haru_trace.py` — tracer + agent runner
- `examples/haru_sentry_tracing_demo.py` — demo
- `tests/test_haru_trace.py` — tests
- `experiments/sentry-tracing/SUBMISSION.md` — dev.to draft

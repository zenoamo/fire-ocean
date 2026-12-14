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

1. `clean-fact` — PASS, admitted to memory
2. `hearsay-false-pass` — main grammar asserts a hearsay
   sentence; gate alone would PASS, independent checker FAILs,
   admission refused
3. `held-modality` — HOLD, not admitted

## Run locally (no account)

```bash
python examples/haru_sentry_tracing_demo.py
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
       python examples/haru_sentry_tracing_demo.py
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

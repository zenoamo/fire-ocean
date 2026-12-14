"""HARU audit-agent tracing demo (Sentry Agent Tracing ready).

Run locally (no account needed, spans recorded to JSON):

    python examples/haru_sentry_tracing_demo.py

Send traces to Sentry as well:

    pip install -e ".[sentry]"
    SENTRY_DSN=https://...@...ingest.sentry.io/... \
        python examples/haru_sentry_tracing_demo.py

Three scenarios: a clean fact (PASS, admitted), a hearsay
sentence the main grammar asserts (the gate alone would PASS;
the independent checker FAILs it and admission is refused), and
held modality (HOLD).  Example sentences are invented; no
sealed evaluation content is used.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import SCENARIOS, Tracer, run_audit_agent


def main() -> None:
    tracer = Tracer()
    print(f"sentry_active={tracer.sentry_active} "
          f"(dsn {'set' if tracer.dsn else 'not set'})")
    memory = HaruMemory()
    for scenario, text, hypothesis in SCENARIOS:
        result = run_audit_agent(
            tracer, scenario, text, memory,
            hypothesis=hypothesis)
        print(f"\n== {scenario} ==")
        print(f"  claim_kinds={result.claim_kinds} "
              f"gate={result.gate_decision} "
              f"gate_without_independent="
              f"{result.gate_without_independent} "
              f"independent={result.independent_decision} "
              f"admitted={result.admitted}")
        if result.verdict_status is not None:
            print(f"  verdict={result.verdict_status} "
                  f"accepted={result.verdict_accepted}")
    print("\n== trace tree ==")
    print(tracer.render_tree())
    out = Path(__file__).with_name("haru_trace_spans.json")
    out.write_text(tracer.to_json(), encoding="utf-8")
    print(f"\nlocal span JSON: {out}")
    if tracer.sentry_active:
        import sentry_sdk

        sentry_sdk.flush(timeout=5)
        print("flushed traces to Sentry; open your Sentry "
              "project's Traces / Agents view to screenshot.")


if __name__ == "__main__":
    main()

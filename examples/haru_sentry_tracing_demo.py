"""HARU audit-agent tracing demo (Sentry Agent Tracing ready).

Local (no account needed, spans recorded to JSON):

    python examples/haru_sentry_tracing_demo.py --mode both

Before/after proof, sent to Sentry (environment tag separates
the two agents in the Agents dashboard):

    pip install -e ".[sentry]"
    SENTRY_DSN=https://...@...ingest.sentry.io/... \
        python examples/haru_sentry_tracing_demo.py \
            --mode before --extended --conversation --runs 5
    SENTRY_DSN=... python examples/haru_sentry_tracing_demo.py \
            --mode fixed --extended --conversation --runs 5

Latency/outcome stats (local only, no Sentry traffic):

    python examples/haru_sentry_tracing_demo.py --benchmark 20

Modes: ``before`` = pre-fix agent (no independent checker;
legacy admission simulated into a list sink, never into
HaruMemory).  ``fixed`` = current agent.  Example sentences
are invented; no sealed evaluation content is used.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import (
    EXTENDED_SCENARIOS,
    SCENARIOS,
    Tracer,
    benchmark,
    run_audit_agent,
    run_conversation,
    run_extended,
)


def run_mode(mode: str, args: argparse.Namespace) -> Tracer:
    tracer = Tracer(
        environment=f"sentry-challenge-{mode}")
    print(f"\n### mode={mode} sentry_active="
          f"{tracer.sentry_active} environment="
          f"sentry-challenge-{mode}")
    for repeat in range(args.runs):
        if args.extended:
            results = run_extended(tracer, mode=mode)
            expected = {name: exp for name, _t, exp
                        in EXTENDED_SCENARIOS}
            for r in results:
                mark = ("ok " if r.outcome
                        == expected[r.scenario] else "XX ")
                print(f"  {mark}{r.scenario:20s} "
                      f"kinds={','.join(r.claim_kinds):12s} "
                      f"gate={r.gate_decision:5s} "
                      f"independent="
                      f"{r.independent_decision:7s} "
                      f"admitted={r.admitted!s:5s} "
                      f"outcome={r.outcome}")
        else:
            memory = HaruMemory()
            legacy_sink: list = []
            for scenario, text, hypothesis in SCENARIOS:
                r = run_audit_agent(
                    tracer, scenario, text, memory,
                    hypothesis=hypothesis, mode=mode,
                    legacy_sink=legacy_sink)
                print(f"  {scenario:20s} gate="
                      f"{r.gate_decision:5s} independent="
                      f"{r.independent_decision:7s} "
                      f"admitted={r.admitted!s:5s} "
                      f"outcome={r.outcome}")
        if args.conversation:
            conv = run_conversation(tracer, mode=mode)
            print(f"  conversation {conv['conversation_id']}: "
                  f"turns={len(conv['turns']) + 1} "
                  f"corrected={conv['corrected']} "
                  f"memory={conv['memory_stats']} "
                  f"legacy_records={conv['legacy_records']}")
        if repeat == 0 and args.runs > 1:
            print(f"  ... repeating x{args.runs}")
    if tracer.sentry_active:
        import sentry_sdk

        sentry_sdk.flush(timeout=5)
        print("flushed traces to Sentry; open Traces / "
              "Agents / Conversations to screenshot.")
    return tracer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("before", "fixed", "both"),
        default="fixed")
    parser.add_argument("--extended", action="store_true",
                        help="run the 9-scenario set")
    parser.add_argument("--conversation", action="store_true",
                        help="add a 3-turn conversation session")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--benchmark", type=int, default=0, metavar="N",
        help="local latency/outcome stats over N repeats "
             "(both modes); no Sentry traffic")
    args = parser.parse_args()

    if args.benchmark:
        for mode in ("before", "fixed"):
            print(json.dumps(
                benchmark(args.benchmark, mode=mode),
                ensure_ascii=False, indent=2))
        return

    modes = (("before", "fixed") if args.mode == "both"
             else (args.mode,))
    last = None
    for mode in modes:
        last = run_mode(mode, args)
    if last is not None and args.runs == 1:
        print("\n== trace tree (last mode) ==")
        print(last.render_tree())
        out = Path(__file__).with_name("haru_trace_spans.json")
        out.write_text(last.to_json(), encoding="utf-8")
        print(f"\nlocal span JSON: {out}")


if __name__ == "__main__":
    main()

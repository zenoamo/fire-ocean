"""HARU reverse model + autonomous web-search escalation demo.

HOLD cases -> reverse plan (missing info + deterministic
queries) -> web search -> results re-enter through the gate.
The held sentence itself is never admitted.

Default: recorded fixtures (labeled).  --live uses real
DuckDuckGo/Wikipedia through SSRF-guarded Fire Ocean sources.

Run: python examples/haru_reverse_demo.py [--live]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_reverse import (
    ReverseEscalator, SearchResult, fixture_search, live_search,
    reverse_claim)
from fire_ocean.haru_trace import Tracer

FIXTURES = {
    "東京": [
        SearchResult(
            "東京", "東京は日本の首都である。人口は約1400万人である。",
            "https://ja.wikipedia.org/wiki/東京"),
        SearchResult(
            "日本の首都", "日本の首都は東京である。",
            "https://www.japan.go.jp/example"),
    ],
    "金利": [
        SearchResult(
            "金利と株価", "金利が上がれば株価は下がる傾向があるとの報告がある。",
            "https://example-news.jp/markets"),
    ],
    "彼": [
        SearchResult(
            "来訪", "彼は来た。彼は会議に出席した。",
            "https://example-blog.jp/diary"),
    ],
}

CASES = (
    ("hearsay", "東京は日本の首都だとの噂だ。"),
    ("conditional", "金利が上がれば株価は下がる。"),
    ("pronoun", "彼は来た。"),
    ("fast-pass", "大阪は日本の都市である。"),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="real web search (network)")
    args = parser.parse_args()
    mode = "LIVE web search" if args.live else \
        "recorded fixtures (labeled, no network)"
    print(f"HARU reverse escalation demo — {mode}")
    print("重みゼロ: templates + gate, no learned parameters\n")
    tracer = Tracer(dsn="")
    search = live_search() if args.live else fixture_search(
        FIXTURES)
    escalator = ReverseEscalator(search, tracer=tracer)
    for name, text in CASES:
        plan = reverse_claim(text)
        outcome = escalator.resolve(text)
        print(f"[{name}] {text}")
        print(f"  gate={outcome.initial_gate} -> "
              f"{outcome.outcome} "
              f"(queries={outcome.queries_used} "
              f"results={outcome.results_seen} "
              f"roots={outcome.independent_roots})")
        print(f"  missing: "
              f"{[m.kind for m in plan.missing]}")
        print(f"  queries: {list(plan.queries[:3])}")
        print(f"  detail: {outcome.detail}")
        for sentence in outcome.admitted_sentences:
            print(f"  admitted via gate: {sentence}")
        print()
    print(tracer.render_tree())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

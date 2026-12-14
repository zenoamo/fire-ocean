"""Tiered HARU -> LLM -> human escalation demo + benchmark.

Run: python examples/haru_tiered_demo.py [--benchmark N]
With SENTRY_DSN set (and sentry-sdk installed) traces go to
Sentry environment ``sentry-challenge-tiered``.

The LLM tier is a labelled stub simulation (no API key);
latency/token figures for that tier are assumptions, HARU
latency is measured.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_router import StubLLM, TieredRouter
from fire_ocean.haru_trace import EXTENDED_SCENARIOS, Tracer

# Mixed invented corpus: (text, expected final outcome category)
# admit = stored (fact or non-fact kind), block = gate FAIL,
# llm/human = escalated beyond HARU.
MIXED_CORPUS: tuple[tuple[str, str], ...] = (
    ("猫は動物だ。", "admit"),
    ("水は100度で沸騰する。", "admit"),
    ("東京は日本の首都だ。", "admit"),
    ("彼は学生だ。", "escalate"),  # pronoun: unresolved ref
    ("明日は雨だとの噂だ。", "block"),
    ("新製品が出るらしい。", "escalate"),
    ("雨が降れば、試合は中止だ。", "admit"),
    ("明日晴れてほしい。", "admit"),
    ("たぶん彼は来るだろう。", "admit"),
    ("物語の中で、竜は空を飛んだ。", "admit"),
    ("彼は犯人ではない。", "escalate"),
    ("彼は「明日行く」と言った。", "escalate"),
    ("彼の心は氷だ。", "escalate"),
    ("彼女は来るかもしれない。", "escalate"),  # pronoun
    ("成功してほしいと願っている。", "admit"),
    ("もし時間があれば、手伝う。", "admit"),
    ("彼は医者だ。", "escalate"),  # pronoun
    ("地球は丸い。", "admit"),
    ("その話は嘘だとの噂だ。", "block"),
    ("彼は「もう帰る」と言った。", "escalate"),
)


def run_benchmark(repeats: int) -> dict:
    router = TieredRouter(llm=StubLLM(), tracer=Tracer(dsn=""))
    correct = 0
    total = 0
    haru_lat: list[float] = []
    for _ in range(repeats):
        for text, expected in MIXED_CORPUS:
            d = router.route(text)
            total += 1
            haru_lat.append(d.haru_latency_ms)
            got = ("escalate" if d.tier in ("llm", "human")
                   else d.outcome)
            if got == expected:
                correct += 1
    summary = router.metrics.summary()
    summary.update({
        "corpus_size": len(MIXED_CORPUS),
        "repeats": repeats,
        "routing_accuracy": round(correct / total, 4),
        "haru_latency_p95_ms": round(
            statistics.quantiles(haru_lat, n=20)[18], 3)
        if len(haru_lat) >= 20 else round(max(haru_lat), 3),
        "human_queue_pending": len(
            [i for i in router.review_queue if not i.resolved]),
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=int, default=5)
    args = parser.parse_args()

    tracer = Tracer(environment="sentry-challenge-tiered")
    router = TieredRouter(llm=StubLLM(), tracer=tracer)
    print(f"sentry_active={tracer.sentry_active}")
    for name, text, _expected in EXTENDED_SCENARIOS:
        d = router.route(text)
        print(f"{name:20s} gate={d.haru_gate:10s} "
              f"tier={d.tier:5s} outcome={d.outcome:7s} "
              f"haru={d.haru_latency_ms:.2f}ms "
              f"total={d.latency_ms:.0f}ms  {d.reason}")
    print("\nreview queue:")
    for item in router.review_queue:
        print(f"  #{item.item_id} {item.reason}")
    print("\nscenario metrics:",
          json.dumps(router.metrics.summary(),
                     ensure_ascii=False))
    print("\nbenchmark:",
          json.dumps(run_benchmark(args.benchmark),
                     ensure_ascii=False))
    if tracer.sentry_active:
        import sentry_sdk
        sentry_sdk.flush(timeout=5)
        print("flushed traces to Sentry "
              "(env sentry-challenge-tiered)")


if __name__ == "__main__":
    main()

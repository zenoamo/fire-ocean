"""HARU conversation demo: zero-weight dialogue.

Scripted 10-turn conversation showing epistemic status kept
visible: teach / pronoun resolution / rumor / answer with
provenance / correction with history / conditional / wish /
abstain + reverse search plan / pronoun clarification.

Interactive mode: --interactive reads stdin lines until EOF
or さようなら.

Run: python examples/haru_conversation_demo.py [--interactive]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_conversation import HaruConversation

SCRIPT = (
    "田中さんは医師だ。",
    "彼は大阪に住んでいる。",
    "明日は雨だとの噂だ。",
    "田中さんは医師ですか。",
    "訂正：田中さんは看護師だ。",
    "田中さんは何者ですか。",
    "雨が降れば試合は中止だ。",
    "明日は晴れてほしい。",
    "東京は日本の首都ですか。",
    "佐藤さんは教師だ。彼女はピアノを弾いた。",
)


def run_script() -> int:
    print("HARU conversation demo — 重みゼロ "
          "(templates + gate, learned parameters: 0)\n")
    conv = HaruConversation()
    turns = [conv.say(text) for text in SCRIPT]
    print(conv.transcript(turns))
    print("\n--- summary ---")
    for key, value in conv.summary().items():
        print(f"{key}: {value}")
    print("\n--- memory history (superseded kept) ---")
    for row in conv.memory.history():
        mark = "superseded" if row["superseded"] else "live"
        print(f"[{mark}] {row['source_text']} "
              f"({row['provenance']['source_id']})")
    print("\n--- held ledger (not facts) ---")
    for item in conv.held:
        print(f"[{item.status}] turn {item.turn}: {item.text}")
    return 0


def run_interactive() -> int:
    print("HARU conversation — 重みゼロ。話しかけてね"
          "（終了: さようなら / EOF）")
    conv = HaruConversation()
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        result = conv.say(text)
        print(f"HARU ({result.action}/{result.epistemic}): "
              f"{result.reply}")
        if text.rstrip("。．") == "さようなら":
            break
    print(conv.summary())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true",
                        help="read dialogue lines from stdin")
    args = parser.parse_args()
    return run_interactive() if args.interactive \
        else run_script()


if __name__ == "__main__":
    raise SystemExit(main())

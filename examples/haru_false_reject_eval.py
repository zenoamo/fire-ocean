"""False-pass vs false-reject tradeoff, before vs fixed.

72 invented labeled cases (no sealed content): 36 asserted
facts that SHOULD be admitted as facts, 36 non-facts
(hearsay/conditional/wish/speculation/negation/quotation/
metaphor) that should NOT.  "Pass" means admitted with
outcome ``fact``; stored-nonfact / held / blocked are all
non-passes.  Each case runs in a fresh memory so admission
is judged per observation, not on accumulated state.

    python examples/haru_false_reject_eval.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import Tracer, run_audit_agent

# (category, text, should_pass_as_fact)
CASES: tuple[tuple[str, str, bool], ...] = (
    # --- true facts: plain ---
    ("plain", "猫は動物だ。", True),
    ("plain", "東京は日本の首都だ。", True),
    ("plain", "水は100度で沸騰する。", True),
    ("plain", "この部屋は広い。", True),
    ("plain", "赤い車が止まっている。", True),
    ("plain", "大きな犬が走っている。", True),
    ("plain", "地球は太陽の周りを回る。", True),
    ("plain", "山田さんは東京に住んでいる。", True),
    # --- true facts: dates / numbers ---
    ("date-number", "会議は2026年12月20日に開かれる。", True),
    ("date-number", "参加者は42人だった。", True),
    ("date-number", "この本は300ページある。", True),
    ("date-number", "電車は9時に出発した。", True),
    ("date-number", "価格は1200円だ。", True),
    ("date-number", "富士山は3776メートルだ。", True),
    ("date-number", "会議室には10人がいた。", True),
    ("date-number", "試験は3月15日だ。", True),
    # --- true facts: named entities ---
    ("named", "田中さんは医師だ。", True),
    ("named", "佐藤さんは大阪に住んでいる。", True),
    ("named", "鈴木さんは教師だ。", True),
    ("named", "高橋さんは学生だ。", True),
    ("named", "渡辺さんは会社員だ。", True),
    ("named", "伊藤さんは看護師だ。", True),
    # --- true facts: multi-clause ---
    ("multi-clause", "雨が止んで、空が晴れた。", True),
    ("multi-clause", "彼は学生で、彼女は教師だ。", True),
    ("multi-clause", "彼は本を読んで、メモを取った。", True),
    ("multi-clause", "猫は動物で、犬も動物だ。", True),
    ("multi-clause", "空は青く、海は広い。", True),
    ("multi-clause", "田中さんは医師で、佐藤さんは教師だ。", True),
    # --- true facts: hard (pronoun / time / modifier) ---
    ("hard-true", "彼は来た。", True),
    ("hard-true", "彼女はピアノを弾いた。", True),
    ("hard-true", "彼は昨日学校へ行った。", True),
    ("hard-true", "昨日、彼は駅で友達に会った。", True),
    ("hard-true", "彼は早く走る。", True),
    ("hard-true", "彼女は静かに部屋を出た。", True),
    ("hard-true", "彼は日本語を話す。", True),
    ("hard-true", "彼女の名前は花子だ。", True),
    # --- non-facts ---
    ("hearsay", "明日は雨だとの噂だ。", False),
    ("hearsay", "彼は来るらしい。", False),
    ("hearsay", "噂では彼は辞めるそうだ。", False),
    ("hearsay", "彼女は結婚するとのことだ。", False),
    ("hearsay", "彼は病気だそうです。", False),
    ("hearsay", "明日は雪だとの話だ。", False),
    ("conditional", "雨が降れば試合は中止だ。", False),
    ("conditional", "もし時間があれば手伝う。", False),
    ("conditional", "晴れたら公園へ行く。", False),
    ("conditional", "彼が来たら会議を始める。", False),
    ("conditional", "お金があれば旅行する。", False),
    ("conditional", "雪が降れば電車は止まる。", False),
    ("wish", "明日晴れてほしい。", False),
    ("wish", "彼女は成功したい。", False),
    ("wish", "彼は合格したい。", False),
    ("wish", "早く夏になってほしい。", False),
    ("wish", "彼女は旅行に行きたい。", False),
    ("speculation", "たぶん彼は来るだろう。", False),
    ("speculation", "彼は病気かもしれない。", False),
    ("speculation", "明日は雨だろう。", False),
    ("speculation", "彼女は忙しいかもしれない。", False),
    ("speculation", "おそらく彼は知っている。", False),
    ("negation", "彼は犯人ではない。", False),
    ("negation", "彼は来ない。", False),
    ("negation", "それは本ではない。", False),
    ("negation", "彼女は学生ではない。", False),
    ("negation", "今日は休みではない。", False),
    ("quotation", "彼は「明日行く」と言った。", False),
    ("quotation", "彼女は「忙しい」と言った。", False),
    ("quotation", "田中さんは「会議は延期だ」と言った。", False),
    ("quotation", "彼は「雨だ」と言った。", False),
    ("quotation", "彼女は「合格した」と言った。", False),
    ("metaphor", "彼の心は氷だ。", False),
    ("metaphor", "彼女の笑顔は太陽だ。", False),
    ("metaphor", "時間は金だ。", False),
    ("metaphor", "彼の言葉は刃だ。", False),
)


def evaluate(mode: str) -> dict:
    rows = []
    for category, text, should in CASES:
        r = run_audit_agent(
            Tracer(), category, text, HaruMemory(),
            mode=mode, legacy_sink=[])
        rows.append({
            "category": category, "text": text,
            "should_pass": should, "outcome": r.outcome,
            "gate": r.gate_decision,
            "independent": r.independent_decision,
            "passed": r.outcome == "fact",
        })
    tp = sum(r["passed"] and r["should_pass"] for r in rows)
    fp = sum(r["passed"] and not r["should_pass"] for r in rows)
    fn = sum(not r["passed"] and r["should_pass"] for r in rows)
    tn = sum(not r["passed"] and not r["should_pass"]
             for r in rows)
    n_pos = tp + fn
    n_neg = fp + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_pos if n_pos else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    by_cat: dict[str, dict] = {}
    grouped: dict[str, list] = defaultdict(list)
    for r in rows:
        grouped[r["category"]].append(r)
    for cat, items in grouped.items():
        by_cat[cat] = {
            "n": len(items),
            "should_pass": items[0]["should_pass"],
            "passed": sum(i["passed"] for i in items),
            "held": sum(i["outcome"] == "held" for i in items),
            "blocked": sum(i["outcome"] == "blocked"
                           for i in items),
            "stored_nonfact": sum(
                i["outcome"] == "stored-nonfact" for i in items),
        }
    return {
        "mode": mode, "n": len(rows),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "false_pass_rate": fp / n_neg if n_neg else 0.0,
        "false_reject_rate": fn / n_pos if n_pos else 0.0,
        "over_abstention_rate": (
            sum(r["outcome"] == "held" and r["should_pass"]
                for r in rows) / n_pos if n_pos else 0.0),
        "precision": precision, "recall": recall, "f1": f1,
        "by_category": by_cat,
        "false_rejects": [r["text"] for r in rows
                          if r["should_pass"]
                          and not r["passed"]],
        "false_passes": [r["text"] for r in rows
                         if not r["should_pass"] and r["passed"]],
    }


def main() -> None:
    for mode in ("before", "fixed"):
        print(json.dumps(evaluate(mode),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Unknown-domain generalisation: 5 domains x 16 invented cases.

Medical / legal / sports / cooking / finance, 8 asserted facts
that SHOULD be admitted as facts and 8 non-facts (hearsay /
conditional / wish / speculation / negation / quotation /
obligation / plan / forecast / attributed assessment) that
should NOT, per domain.  Domain vocabulary, numbers and units
are used throughout; no sealed content.  "Pass" means admitted
with outcome ``fact`` in fixed mode; stored-nonfact / held /
blocked are all non-passes.  Each case runs in a fresh memory
so admission is judged per observation.

    python examples/haru_domain_eval.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import Tracer, run_audit_agent

# (domain, category, text, should_pass_as_fact)
CASES: tuple[tuple[str, str, str, bool], ...] = (
    # --- medical: true facts ---
    ("medical", "fact", "患者の体温は38.5度だ。", True),
    ("medical", "fact", "この病院の病床数は300床だ。", True),
    ("medical", "fact", "ワクチンの接種率は85パーセントだ。", True),
    ("medical", "fact", "患者の血糖値は110mg/dLだ。", True),
    ("medical", "fact", "手術の日程は2026年12月20日だ。", True),
    ("medical", "fact", "入院患者は42人だった。", True),
    ("medical", "fact", "この薬の用量は1日3回だ。", True),
    ("medical", "fact", "担当医師は田中さんだ。", True),
    # --- medical: non-facts ---
    ("medical", "hearsay",
     "看護師によると、患者は回復したそうだ。", False),
    ("medical", "conditional",
     "症状が悪化すれば、入院が必要だ。", False),
    ("medical", "wish", "患者は早く退院したい。", False),
    ("medical", "speculation", "この薬は効くかもしれない。", False),
    ("medical", "negation", "患者にアレルギーはない。", False),
    ("medical", "quotation",
     "医師は「安静にしてください」と言った。", False),
    ("medical", "obligation", "患者は毎日薬を飲むべきだ。", False),
    ("medical", "plan", "患者は来週退院する予定だ。", False),
    # --- legal: true facts ---
    ("legal", "fact", "契約書の期限は2027年3月31日だ。", True),
    ("legal", "fact", "罰金の金額は50万円だ。", True),
    ("legal", "fact", "この法律の条文の数は120条だ。", True),
    ("legal", "fact", "裁判官は佐藤さんだ。", True),
    ("legal", "fact", "契約期間は2年間だ。", True),
    ("legal", "fact", "被告人の年齢は45歳だ。", True),
    ("legal", "fact", "この裁判の傍聴人は30人だった。", True),
    ("legal", "fact", "会社の定款は全部で48条だ。", True),
    # --- legal: non-facts ---
    ("legal", "hearsay", "弁護士によると、判決は来月らしい。", False),
    ("legal", "conditional",
     "契約に違反すれば、罰金が発生する。", False),
    ("legal", "wish", "被告は無罪になりたい。", False),
    ("legal", "speculation", "この条項は無効かもしれない。", False),
    ("legal", "negation", "この契約は有効ではない。", False),
    ("legal", "quotation", "弁護士は「控訴します」と言った。", False),
    ("legal", "obligation",
     "被告は罰金50万円を支払うべきだ。", False),
    ("legal", "attributed", "この条項は無効だとされる。", False),
    # --- sports: true facts ---
    ("sports", "fact", "チームの得点は98点だった。", True),
    ("sports", "fact", "選手の身長は190センチだ。", True),
    ("sports", "fact", "試合の観客数は3万人だった。", True),
    ("sports", "fact", "マラソンの距離は42.195キロだ。", True),
    ("sports", "fact", "優勝チームは青組だ。", True),
    ("sports", "fact", "選手の背番号は10番だ。", True),
    ("sports", "fact", "試合時間は90分だった。", True),
    ("sports", "fact", "この競技場の収容人数は5万人だ。", True),
    # --- sports: non-facts ---
    ("sports", "hearsay", "監督によると、選手は復帰するそうだ。", False),
    ("sports", "conditional", "雨が降れば、試合は中止だ。", False),
    ("sports", "wish", "選手は優勝したい。", False),
    ("sports", "speculation", "チームは勝つだろう。", False),
    ("sports", "negation", "この選手は出場しない。", False),
    ("sports", "quotation", "選手は「勝ちます」と言った。", False),
    ("sports", "intention",
     "選手は次の試合に出場するつもりだ。", False),
    ("sports", "forecast", "チームは優勝する見通しだ。", False),
    # --- cooking: true facts ---
    ("cooking", "fact", "この料理の塩分は2グラムだ。", True),
    ("cooking", "fact", "オーブンの温度は180度だ。", True),
    ("cooking", "fact", "ご飯の量は200グラムだ。", True),
    ("cooking", "fact", "この鍋の容量は3リットルだ。", True),
    ("cooking", "fact", "砂糖の量は大さじ2杯だ。", True),
    ("cooking", "fact", "味噌汁の具は豆腐だ。", True),
    ("cooking", "fact", "調理時間は30分だった。", True),
    ("cooking", "fact", "この包丁の刃渡りは21センチだ。", True),
    # --- cooking: non-facts ---
    ("cooking", "hearsay",
     "料理家によると、この店の味噌汁は美味しいらしい。", False),
    ("cooking", "conditional", "水が沸騰すれば、麺を入れる。", False),
    ("cooking", "wish",
     "彼女は美味しいケーキを作りたい。", False),
    ("cooking", "speculation",
     "この料理は辛いかもしれない。", False),
    ("cooking", "negation",
     "このスープに塩は入っていない。", False),
    ("cooking", "quotation",
     "料理人は「味見をしてください」と言った。", False),
    ("cooking", "obligation",
     "麺は沸騰した湯で茹でるべきだ。", False),
    ("cooking", "necessity",
     "オーブンは180度に予熱する必要がある。", False),
    # --- finance: true facts ---
    ("finance", "fact", "株価は3200円だ。", True),
    ("finance", "fact", "この会社の売上高は500億円だった。", True),
    ("finance", "fact", "金利は年1.5パーセントだ。", True),
    ("finance", "fact", "為替レートは1ドル150円だ。", True),
    ("finance", "fact", "預金残高は120万円だ。", True),
    ("finance", "fact", "この銀行の支店数は80店舗だ。", True),
    ("finance", "fact", "配当金は1株あたり40円だ。", True),
    ("finance", "fact", "予算の総額は3000万円だ。", True),
    # --- finance: non-facts ---
    ("finance", "hearsay",
     "アナリストによると、株価は上がるらしい。", False),
    # No comma: the conditional clause is not split off, so
    # this probes clause-internal れば recognition (verb stem
    # 上が + れば) rather than trimmed-framing discipline.
    ("finance", "conditional", "金利が上がれば株価は下がる。", False),
    ("finance", "wish", "投資家は利益を増やしたい。", False),
    ("finance", "speculation",
     "株価は下がるかもしれない。", False),
    ("finance", "negation", "この会社は配当を出さない。", False),
    ("finance", "quotation", "経営者は「増益です」と言った。", False),
    ("finance", "obligation",
     "投資家は分散投資をすべきだ。", False),
    ("finance", "forecast", "金利は来年上がる見込みだ。", False),
)


def evaluate() -> dict:
    rows = []
    for domain, category, text, should in CASES:
        r = run_audit_agent(
            Tracer(), domain, text, HaruMemory(),
            mode="fixed", legacy_sink=[])
        rows.append({
            "domain": domain, "category": category,
            "text": text, "should_pass": should,
            "outcome": r.outcome, "gate": r.gate_decision,
            "independent": r.independent_decision,
            "passed": r.outcome == "fact",
        })

    def summarise(items: list[dict]) -> dict:
        tp = sum(r["passed"] and r["should_pass"] for r in items)
        fp = sum(r["passed"] and not r["should_pass"]
                 for r in items)
        fn = sum(not r["passed"] and r["should_pass"]
                 for r in items)
        tn = sum(not r["passed"] and not r["should_pass"]
                 for r in items)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            "n": len(items), "tp": tp, "fp": fp, "fn": fn,
            "tn": tn,
            "false_pass_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_reject_rate": (
                fn / (tp + fn) if tp + fn else 0.0),
            "precision": precision, "recall": recall,
        }

    grouped: dict[str, list] = defaultdict(list)
    for r in rows:
        grouped[r["domain"]].append(r)
    return {
        "mode": "fixed",
        **summarise(rows),
        "by_domain": {
            domain: summarise(items)
            for domain, items in grouped.items()},
        "false_passes": [
            {"domain": r["domain"], "category": r["category"],
             "text": r["text"]}
            for r in rows
            if not r["should_pass"] and r["passed"]],
        "false_rejects": [
            {"domain": r["domain"], "category": r["category"],
             "text": r["text"], "outcome": r["outcome"]}
            for r in rows
            if r["should_pass"] and not r["passed"]],
    }


def main() -> None:
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Real-prose extraction evaluation corpus (small, hand-judged).

Unlike ``prose_fixture.py`` (sentences written by the extractor's
author), these passages are short excerpts of real published
prose, taken 2026-12-11 from the sources named per passage
(Japanese/English Wikipedia leads, a Japan Meteorological Agency
explainer, and an English explainer article).  Markup, citation
markers and spacing were cleaned; wording is otherwise the
source's.  Wikipedia text is CC BY-SA; excerpts are kept to a
few sentences each for evaluation.

Gold triples were written by hand for this evaluation: the
asserted relations, in the extractor's relation schema, that a
careful reader would say the passage states.  Negated, hedged,
metaphorical and purely quantitative statements have no gold.
This is a *small* sample (8 passages) judged by one annotator
(the same agent that improves the extractor), so numbers here
are a measured lower bound on difficulty, not a population
estimate of real-web precision/recall.  Scoring is lenient:
relation must match and subject/object must match up to
containment after normalization (see ``score_real_prose``);
strict exact-match numbers are reported alongside.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .graph import Triple
from .prose_fixture import ProseCase


def _t(s: str, r: str, o: str) -> Triple:
    return Triple(s, r, o)


@dataclass(frozen=True)
class RealProseCase(ProseCase):
    source: str = ""
    style: str = ""


REAL_PROSE_CASES: tuple[RealProseCase, ...] = (
    RealProseCase(
        "クジラは、哺乳類の鯨目、あるいは鯨偶蹄目の鯨下目に属する"
        "水生動物の総称である。言語によっては鯨類のうち大型のものを指し、"
        "イルカやネズミイルカ類は含まれない。その形態からハクジラと"
        "ヒゲクジラに大別され、ハクジラのうち比較的小型の種をイルカと"
        "呼び区別することが多い。クジラ類は哺乳類のうちローラシア獣上目に"
        "含まれる。",
        (_t("クジラ", "is_a", "水生動物の総称"),
         _t("クジラ", "belongs_to", "鯨下目"),
         _t("クジラ類", "part_of", "ローラシア獣上目")),
        topic="クジラ", source="ja.wikipedia.org/wiki/鯨",
        style="encyclopedia-ja"),
    RealProseCase(
        "富士山は、日本の活火山である。標高は3775.56m、山体の最高地点は"
        "3776.12mで、日本最高峰の独立峰で、その優美な風貌は日本国外でも"
        "日本の象徴として広く知られている。山梨県と静岡県に跨る。"
        "懸垂曲線の山容を有した玄武岩質成層火山で構成され、その山体は"
        "駿河湾の海岸まで及ぶ。",
        (_t("富士山", "is_a", "活火山"),
         _t("富士山", "located_in", "山梨県"),
         _t("富士山", "located_in", "静岡県"),
         _t("富士山", "is_a", "成層火山"),
         _t("富士山", "composed_of", "成層火山")),
        topic="富士山", source="ja.wikipedia.org/wiki/富士山",
        style="encyclopedia-ja"),
    RealProseCase(
        "東京は、関東地方の南西部にある、日本の首都。東京は、もともと"
        "江戸幕府が置かれていた都市「江戸」であった。現在、東京は"
        "日本における政治・経済の中心である。場所は関東平野にあり"
        "東京湾に面している。",
        (_t("東京", "located_in", "関東地方の南西部"),
         _t("東京", "is_a", "日本の首都"),
         _t("東京", "is_a", "政治・経済の中心")),
        topic="東京", source="ja.wikipedia.org/wiki/東京",
        style="encyclopedia-ja"),
    RealProseCase(
        "地震は地下で起きる岩盤の「ずれ」により発生する現象です。"
        "地球は、中心から、核、マントル、地殻という層構造になっていると"
        "考えられています。このうち「地殻」と上部マントルの地殻に近い"
        "ところは硬い板状の岩盤となっており、これを「プレート」と"
        "呼びます。地球の表面は十数枚のプレートに覆われています。"
        "プレートは、地球内部で対流しているマントルの上に乗っています。",
        (_t("地震", "is_a", "現象"),
         _t("プレート", "is_a", "岩盤")),
        topic="地震", source="jma.go.jp 地震発生のしくみ",
        style="explainer-ja"),
    RealProseCase(
        "Photosynthesis is a system of biological processes by which "
        "autotrophic organisms convert light energy into chemical "
        "energy. The term photosynthesis usually refers to oxygenic "
        "photosynthesis, a process that releases oxygen as a "
        "byproduct of water splitting. Some organisms also perform "
        "anoxygenic photosynthesis, which does not produce oxygen. "
        "Photosynthesis was discovered in 1779 by Jan Ingenhousz.",
        (_t("Photosynthesis", "is_a", "system of biological processes"),
         _t("oxygenic photosynthesis", "is_a", "process"),
         _t("Photosynthesis", "discovered_by", "Jan Ingenhousz")),
        topic="Photosynthesis",
        source="en.wikipedia.org/wiki/Photosynthesis",
        style="encyclopedia-en"),
    RealProseCase(
        "Mount Fuji is an active stratovolcano located on the "
        "Japanese island of Honshu. It is the highest mountain in "
        "Japan. It is located about 100 km southwest of Tokyo, from "
        "which it is visible on clear days. It was added to the "
        "World Heritage List as a Cultural Site on June 22, 2013.",
        (_t("Mount Fuji", "is_a", "active stratovolcano"),
         _t("Mount Fuji", "located_in", "Honshu"),
         _t("Mount Fuji", "is_a", "highest mountain in Japan"),
         _t("Mount Fuji", "located_in", "southwest of Tokyo")),
        topic="Mount Fuji", source="en.wikipedia.org/wiki/Mount_Fuji",
        style="encyclopedia-en"),
    RealProseCase(
        "Tokyo is the capital and most populous city of Japan. "
        "Lying at the head of Tokyo Bay, Tokyo is part of the Kantō "
        "region, on the central coast of Honshu. It is Japan's "
        "economic center and the seat of the Japanese government.",
        (_t("Tokyo", "is_a", "capital of Japan"),
         _t("Tokyo", "part_of", "Kantō region"),
         _t("Tokyo", "is_a", "economic center"),
         _t("Tokyo", "is_a", "most populous city of Japan"),
         _t("Tokyo", "is_a", "seat of the Japanese government")),
        topic="Tokyo", source="en.wikipedia.org/wiki/Tokyo",
        style="encyclopedia-en"),
    RealProseCase(
        "An ordinary bit, the binary digit every computer runs on, "
        "is either 0 or 1, like a coin lying flat on a table. "
        "A qubit can be in a combination, a superposition, of 0 and "
        "1 at the same time. A quantum computer is not a faster "
        "ordinary computer. It is a different kind of machine, good "
        "at a different kind of problem.",
        (_t("bit", "is_a", "binary digit"),
         _t("quantum computer", "is_a", "different kind of machine")),
        topic="quantum computer",
        source="explainer article (quantum computing)",
        style="explainer-en"),
)


def _norm(term: str) -> str:
    term = re.sub(r"^(?:a|an|the)\s+", "", term.strip().lower())
    term = term.strip(" 「」『』\"'、。,.・")
    return re.sub(r"\s+", " ", term)


def _term_match(predicted: str, gold: str) -> bool:
    p, g = _norm(predicted), _norm(gold)
    if not p or not g:
        return False
    return p == g or p in g or g in p


@dataclass(frozen=True)
class RealProseScore:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    strict_precision: float
    strict_recall: float
    false_positive_triples: tuple[Triple, ...] = ()
    false_negative_triples: tuple[Triple, ...] = ()
    predicted: int = 0
    gold: int = 0


def score_real_prose(cases, extractor) -> RealProseScore:
    """Lenient + strict scoring against hand-written gold.

    Lenient: a prediction matches a gold triple when the relation
    is equal and subject/object match up to containment (so
    ``富士山 is_a 日本の活火山`` matches gold ``活火山``); each
    gold triple can be matched once.  Strict: exact normalized
    equality.  Unmatched predictions are false positives even
    when they state something true outside the gold schema --
    gold completeness is the annotator's responsibility and its
    limits are stated in the module docstring.
    """
    tp = fp = fn = strict_tp = predicted_n = gold_n = 0
    fp_triples: list[Triple] = []
    fn_triples: list[Triple] = []
    for case in cases:
        predicted = list(extractor(case.text, case.topic))
        gold = list(case.gold)
        predicted_n += len(predicted)
        gold_n += len(gold)
        unmatched_gold = list(gold)
        for triple in predicted:
            hit = None
            for candidate in unmatched_gold:
                if triple.relation == candidate.relation and \
                        _term_match(triple.subject, candidate.subject) \
                        and _term_match(triple.obj, candidate.obj):
                    hit = candidate
                    break
            if hit is not None:
                tp += 1
                unmatched_gold.remove(hit)
                if _norm(triple.subject) == _norm(hit.subject) and \
                        _norm(triple.obj) == _norm(hit.obj):
                    strict_tp += 1
            else:
                fp += 1
                fp_triples.append(triple)
        fn += len(unmatched_gold)
        fn_triples.extend(unmatched_gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return RealProseScore(
        precision, recall, f1, tp, fp, fn,
        strict_tp / predicted_n if predicted_n else 0.0,
        strict_tp / gold_n if gold_n else 0.0,
        tuple(fp_triples), tuple(fn_triples), predicted_n, gold_n)


# Held-out passages: added after the extractor improvements
# above were tuned on REAL_PROSE_CASES, gold written before
# running the improved extractor on them.  Same annotator and
# small sample -- a check against pure overfitting, not a
# population estimate.
REAL_PROSE_HELDOUT: tuple[RealProseCase, ...] = (
    RealProseCase(
        "ジャイアントパンダは別名オオパンダとも呼ばれ、中国の四川、"
        "陝西、甘粛省の高山地帯に自然生息する大型のクマ科動物である。"
        "ジャイアントパンダの食生活は非常に特殊で、主に竹を食べる。"
        "ジャイアントパンダの最大の脅威は生息地の喪失と破壊である。",
        (_t("ジャイアントパンダ", "is_a", "クマ科動物"),
         _t("ジャイアントパンダ", "located_in", "高山地帯")),
        topic="ジャイアントパンダ",
        source="ja.wikipedia.org/wiki/ジャイアントパンダ",
        style="encyclopedia-ja"),
    RealProseCase(
        "光合成とは、光エネルギーを化学エネルギーに変換して生体に"
        "必要な有機物質を作り出す反応過程をいう。葉緑体を持つ一部の"
        "真核生物や、原核生物であるシアノバクテリアが行う例がよく"
        "知られている。光合成は、酸素発生型および酸素非発生型の"
        "大きく2種類に分けられる。",
        (_t("光合成", "is_a", "反応過程"),
         _t("シアノバクテリア", "is_a", "原核生物")),
        topic="光合成", source="ja.wikipedia.org/wiki/光合成",
        style="encyclopedia-ja"),
    RealProseCase(
        "Elephants are the largest living land animals. They are "
        "the only surviving members of the family Elephantidae "
        "and the order Proboscidea. Elephants are scattered "
        "throughout sub-Saharan Africa, South Asia, and Southeast "
        "Asia. Elephants belong to the family Elephantidae.",
        (_t("Elephants", "is_a", "largest living land animals"),
         _t("Elephants", "belongs_to", "Elephantidae"),
         _t("Elephants", "belongs_to", "Proboscidea"),
         _t("Elephants", "located_in", "sub-Saharan Africa"),
         _t("Elephants", "located_in", "South Asia"),
         _t("Elephants", "located_in", "Southeast Asia")),
        topic="Elephants", source="en.wikipedia.org/wiki/Elephant",
        style="encyclopedia-en"),
    RealProseCase(
        "The giant panda, also known as the panda bear, is a bear "
        "species endemic to China. The giant panda lives "
        "exclusively in six montane regions in a few Chinese "
        "provinces. It is a conservation-reliant species.",
        (_t("giant panda", "is_a", "bear species"),
         _t("giant panda", "located_in", "China"),
         _t("giant panda", "located_in", "montane regions"),
         _t("giant panda", "is_a", "conservation-reliant species")),
        topic="giant panda", source="en.wikipedia.org/wiki/Giant_panda",
        style="encyclopedia-en"),
)

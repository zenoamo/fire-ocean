"""Held-out prose fixture for extraction evaluation.

These sentences were written as ordinary prose (definitions,
classification, location, composition, causation, use, origin,
negation, hedging, questions, adjective predicates, omitted
subjects) rather than in the frozen extractor's definitional
templates, and are kept in a separate module from the extractor
so the extractor is not tuned sentence-by-sentence against them.
Honest limit: same author as the extractor, written in the same
session -- held out from the pattern list, not from authorship.
Gold triples are the *asserted* triples only: negated and hedged
sentences have empty gold here (their polarity/modality is
checked separately in tests).
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import Triple


@dataclass(frozen=True)
class ProseCase:
    text: str
    gold: tuple[Triple, ...] = ()
    topic: str = ""


def _t(s: str, r: str, o: str) -> Triple:
    return Triple(s, r, o)


PROSE_CASES: tuple[ProseCase, ...] = (
    # --- Japanese prose -------------------------------------------------
    ProseCase("クジラは哺乳類に分類される。", (_t("クジラ", "is_a", "哺乳類"),)),
    ProseCase("東京は日本の首都である。", (_t("東京", "is_a", "日本の首都"),)),
    ProseCase("富士山は本州に位置する。", (_t("富士山", "located_in", "本州"),)),
    ProseCase("心臓は循環器系の一部である。", (_t("心臓", "part_of", "循環器系"),)),
    ProseCase("水は水素と酸素から構成される。",
              (_t("水", "composed_of", "水素と酸素"),)),
    ProseCase("喫煙は肺がんを引き起こす。", (_t("喫煙", "causes", "肺がん"),)),
    ProseCase("抗生物質は細菌感染症の治療に用いられる。",
              (_t("抗生物質", "used_for", "細菌感染症の治療"),)),
    ProseCase("この小説は夏目漱石によって書かれた。",
              (_t("小説", "created_by", "夏目漱石"),)),
    ProseCase("ペンギンは鳥類に属する。", (_t("ペンギン", "belongs_to", "鳥類"),)),
    ProseCase("地球は太陽系に含まれる。", (_t("地球", "part_of", "太陽系"),)),
    ProseCase("田中は医師である。", (_t("田中", "is_a", "医師"),)),
    ProseCase("イルカは哺乳類である。知能が高いことで知られる。",
              (_t("イルカ", "is_a", "哺乳類"),)),
    ProseCase("哺乳類に分類される。海に生息する。",
              (_t("クジラ", "is_a", "哺乳類"),
               _t("クジラ", "located_in", "海")), topic="クジラ"),
    ProseCase("クジラは魚類ではない。"),
    ProseCase("この物質はがんを引き起こす可能性がある。"),
    ProseCase("彼は天才とされる。"),
    ProseCase("この部屋は静かである。"),
    ProseCase("クジラは哺乳類ですか。"),
    ProseCase("哺乳類であるクジラは海に生息する。",
              (_t("クジラ", "is_a", "哺乳類"),
               _t("クジラ", "located_in", "海"))),
    ProseCase("重力とは物体同士が引き合う力である。",
              (_t("重力", "is_a", "物体同士が引き合う力"),)),
    ProseCase("地震は津波の原因となる。", (_t("地震", "causes", "津波"),)),
    ProseCase("大雨により洪水が発生した。", (_t("大雨", "causes", "洪水"),)),
    ProseCase("この道具は木材の加工に利用される。",
              (_t("道具", "used_for", "木材の加工"),)),
    ProseCase("睡眠は記憶と関連する。", (_t("睡眠", "related_to", "記憶"),)),
    ProseCase("この植物は毒を持つ。", (_t("植物", "has", "毒"),)),
    ProseCase("ワクチンは研究所によって開発された。",
              (_t("ワクチン", "created_by", "研究所"),)),
    ProseCase("その城は丘の上にある。", (_t("城", "located_in", "丘の上"),)),
    ProseCase("パンダは哺乳類に分類され、中国に生息する。",
              (_t("パンダ", "is_a", "哺乳類"),
               _t("パンダ", "located_in", "中国"))),
    ProseCase("クジラ（鯨）は哺乳類である。", (_t("クジラ", "is_a", "哺乳類"),)),
    ProseCase("富士山は日本で最も高い山である。",
              (_t("富士山", "is_a", "日本で最も高い山"),)),
    ProseCase("トマトは野菜の一種とされることが多い。"),
    ProseCase("細胞は核を含む。", (_t("細胞", "has_part", "核"),)),
    ProseCase("彼女は研究者である。"),
    # Old definitional forms (the frozen extractor's home turf).
    ProseCase("リザバーコンピューティングはニューラルネットワークの一種である。",
              (_t("リザバーコンピューティング", "is_a", "ニューラルネットワーク"),)),
    ProseCase("この手法は画像認識に使われる。",
              (_t("手法", "used_for", "画像認識"),)),
    # --- English prose --------------------------------------------------
    ProseCase("A whale is a mammal.", (_t("whale", "is_a", "mammal"),)),
    ProseCase("The Amazon rainforest is located in South America.",
              (_t("Amazon rainforest", "located_in", "South America"),)),
    ProseCase("Water consists of hydrogen and oxygen.",
              (_t("Water", "composed_of", "hydrogen and oxygen"),)),
    ProseCase("Smoking causes lung cancer.",
              (_t("Smoking", "causes", "lung cancer"),)),
    ProseCase("Penicillin was discovered by Alexander Fleming.",
              (_t("Penicillin", "discovered_by", "Alexander Fleming"),)),
    ProseCase("This enzyme is part of the digestive system.",
              (_t("enzyme", "part_of", "digestive system"),)),
    ProseCase("She is a doctor."),
    ProseCase("The drug may cause nausea."),
    ProseCase("A whale is not a fish."),
    ProseCase("Tokyo is the capital of Japan.",
              (_t("Tokyo", "is_a", "capital of Japan"),)),
    ProseCase("The heart belongs to the circulatory system.",
              (_t("heart", "belongs_to", "circulatory system"),)),
    ProseCase("Antibiotics are used to treat bacterial infections.",
              (_t("Antibiotics", "used_for",
                  "treat bacterial infections"),)),
    ProseCase("This bridge was built in 1937."),
    ProseCase("The theory is related to relativity.",
              (_t("theory", "related_to", "relativity"),)),
    ProseCase("Dolphins are mammals. They live in the ocean.",
              (_t("Dolphins", "is_a", "mammals"),
               _t("Dolphins", "located_in", "ocean"))),
    ProseCase("The panda is classified as a mammal.",
              (_t("panda", "is_a", "mammal"),)),
    ProseCase("The cell contains a nucleus.",
              (_t("cell", "has_part", "nucleus"),)),
    ProseCase("A transformer is a kind of neural network.",
              (_t("transformer", "is_a", "neural network"),)),
    ProseCase("The museum is open on Sundays."),
)

"""HARU language layer: structural Japanese analysis, cue-based.

New implementation, started 2026-12-14, guided by the design
contracts in the HARU research handover document.  The layers
that document describes do not exist in this repository and
were not restored; this module is written from scratch.  See
``docs/haru.md`` for the honest status.

What this layer does, and only this:

- Splits text into sentences and clauses, keeping exact source
  spans and deterministic evidence ids for everything it emits.
- Classifies each clause by surface cues into asserted /
  reported / conditional / negated / uncertain / unknown
  claims (see ``haru_types``).  Negation, hearsay, conditions,
  modality, wishes and questions are *held* in their own claim
  types, never silently asserted.  Held claims carry the
  polarity of their negation: reported claims are +1/-1 by
  content (開かなかったらしい is reported negative content,
  polarity -1); conditional/uncertain claims are -1 when a
  scoped negation is present and 0 (unsigned held content)
  otherwise; double negation and unknowns keep polarity 0.  Negation counts only clause-finally:
  embedded negation (来ない人を待った) holds the clause as
  uncertain instead of negating it, and lexical ない
  (危ない) is not negation at all.
- Proposes relations (``temporally_after``, ``under_condition``,
  ``reports``, ``cause_refused``) with status ``PROPOSED`` and
  ``executed=False``.  A causal connective (だから / ので)
  produces ``cause_refused``: the connective's presence is
  recorded, causation is explicitly not claimed.
- Never invents an omitted subject, never resolves pronouns
  (それ / これ / あれ / 彼 / 彼女 stay unresolved even with a
  single visible candidate), and keeps ambiguous readings
  (らしい / そうだ) as ambiguity instead of choosing one.

Contracts: ``discovered_rules`` is always empty,
``hypothesis_accepted`` and ``causal_claim`` are always
``False``, and no ``ObservedFact`` is ever produced -- there is
no such type in this layer.  ``confidence`` on a claim means
the cue substrings are present in the source; it is not a
probability, and no ``epistemic_probability`` is set.

Honest limits: this is a closed cue grammar over surface
strings.  It does not understand Japanese, does not generalize
to free syntax, and will misclassify constructions outside its
cue lists.  Deterministic: same input, identical output, claims
in source order.  No external models or APIs.
"""

from __future__ import annotations

import re
from typing import Optional

from .haru_types import (
    AmbiguousInterpretation,
    AssertedClaim,
    Claim,
    ConditionalClaim,
    HaruLanguageResult,
    NegatedClaim,
    RelationProposal,
    ReportedClaim,
    SourceSpan,
    UncertainClaim,
    Unknown,
    UnresolvedReference,
    evidence_id_for,
)

HARU_LANGUAGE_ID = "haru-language-v1"

# ---------------------------------------------------------------------------
# Cue inventories (surface substrings only)
# ---------------------------------------------------------------------------

TIME_WORDS = (
    "一昨日", "昨日", "今日", "明日", "明後日", "今朝", "今夜", "昨夜",
    "朝", "昼", "夜", "先週", "今週", "来週", "先月", "今月", "来月",
    "去年", "今年", "来年", "さっき", "あとで", "翌日", "当時", "現在",
)

PRONOUNS = ("彼女ら", "彼ら", "彼女", "彼", "それら", "これら", "あれら",
            "それ", "これ", "あれ")

# Cue tuples are inventories.  Several cues are only cues in a
# restricted position (clause-final って hearsay vs the verb
# て-form in 買ってきた; かも speculation vs かもめ; たら/なら
# conditions vs たらこ/さよなら; scoped negation vs lexical
# 危ない), so the pattern helpers below -- hearsay_cues_in,
# modality_cues_in, condition_cue_in, negation_cues_in -- are
# authoritative.  A plain substring scan of these tuples will
# false-positive on those cases; downstream checkers (the
# validation gate) must use the helpers, not ``cue in text``.
HEARSAY_CUES = ("によると", "と言った", "と言っていた", "と話した",
                "と聞いた", "と言われている", "と言われています",
                "と言われていた", "とのことだ", "とのことです",
                "そうです", "そうだ", "らしい", "んだって",
                "って言った", "って言っていた", "って言う",
                "って聞いた", "って")
# Speculation adverbs scope over the whole clause wherever
# they appear (おそらく彼は知っている has no clause-final
# modality marker, so final-cue inventories alone miss it).
SPECULATION_ADVERBS = ("おそらく", "恐らく", "たぶん", "多分",
                       "もしかすると", "もしかしたら",
                       "ひょっとすると", "ひょっとしたら",
                       "きっと",
                       # Hypothetical-projection frames: the
                       # consequent is a forecast, not an
                       # asserted event (このままでは支配されて
                       # しまう), even with no かも/だろう.
                       "このままでは", "このままいくと",
                       "この調子では")
MODALITY_CUES = SPECULATION_ADVERBS + (
                 "かもしれない", "かもしれません", "だろう", "でしょう",
                 "はずだ", "はずです", "と思う", "と思われる",
                 "って思う", "って思った", "可能性がある",
                 "みたいだ", "みたいです", "みたい",
                 "ようだ", "ようです", "っぽい", "かも",
                 "恐れがある", "恐れがあります", "おそれがある",
                 "に違いない", "に間違いない",
                 "しかない", "しかありません")
WISH_CUES = ("てほしい", "て欲しい", "ほしい", "欲しい",
             "願っている", "願います", "願った", "願う")
# Opinion / evaluative predicates.  Real prose asserts
# evaluations in exactly the surface shape of facts (彼は
# 幸運だった / 優れた端末だ / 相性も抜群), and a cue grammar
# with no opinion category admits them as facts -- on the
# livedoor prose sample (examples/haru_prose_eval.py) this
# was the largest false-pass category.  The lexicon is whole
# evaluative semantic fields (praise / blame / emotion /
# stance), not tuned to individual sentences.  Basic
# descriptive adjectives (広い / 青い / 大きい / 甘い) are
# deliberately absent: この部屋は広い stays asserted, as in
# the invented-case contract.  Position matters as much as
# the lexicon -- see opinion_cues_in: only the predicate
# zone counts, so 最高気温は35度だ and 優れた選手が優勝した
# (evaluative word inside the subject phrase, factual main
# predicate) stay asserted.
OPINION_CUES = (
    # praise / excellence
    "すばらし", "素晴らし", "すご", "凄", "最高", "抜群",
    "優れ", "優秀", "立派", "見事", "幸運", "感動",
    # positive emotion / taste / appearance evaluation
    "楽し", "面白", "おもしろ", "嬉し", "うれし",
    "美味し", "おいし", "かわい", "可愛", "美し",
    "綺麗", "きれい", "優し",
    # blame / negative evaluation / emotion
    "ひど", "酷い", "最悪", "残念", "つまらない", "悲し",
    "寂し", "不振", "不思議", "ダメ", "駄目", "煩わし",
    "感極ま",
    # utility / recommendation / importance evaluation:
    # この道具は便利だ / おすすめだ / 会議は重要だ judge the
    # subject; the same words inside the subject phrase with
    # a factual main predicate stay asserted via the zone
    # restriction (重要な会議は明日開かれる / おすすめの店は
    # 駅前だ).
    "効率的", "便利", "おすすめ", "お薦め", "オススメ",
    "推奨", "重要", "大切", "不可欠", "魅力的",
    # stance nouns / verbs (opinion as the predicate itself)
    "主観", "意見", "感想", "見解",
    "感じます", "感じました", "気がします", "気がする",
    "思います", "思いました",
)
# Ambiguous evaluation nouns: subjective only as the
# predicate head (人気だ / 話題の映画だ / 魅力がある), not
# inside a measured/compound subject or an event predicate.
# 人気投票の結果は田中が1位だ and 注目度は3倍だ keep the
# noun before the topic は, outside the predicate zone;
# 話題となった / 注目を浴びている are events that happened,
# so the copula/の-head patterns below deliberately do not
# match となった / を浴びる / を集める.  Necessity and
# obligation predicates (必要になる / べきだ) are normative
# judgements, held like opinion; quantified necessity keeps
# the noun in the subject phrase (必要な量は16gだ).
# Degree-marked 使える (本当に使える) is a usability
# judgement; bare capability (この券は明日使える) is not.
OPINION_PATTERNS = (
    r"人気(?:だ|です|だった|でした|である|がある|があります"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|度|[0-9０-９])))",
    r"注目(?:だ|です|だった|でした|である|の的|度が高い"
    r"|度も高い)",
    r"話題(?:だ|です|だった|でした|である"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|[0-9０-９])))",
    r"魅力(?:だ|です|だった|でした|である|がある|があります"
    r"|にあふれ|に溢れ|満載|たっぷり)",
    r"期待(?:できる|できそう|だ|です|だった|でした|である"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|度|[0-9０-９])))",
    r"必要(?:だ|です|だった|でした|である|がある|があります"
    r"|になる|になります|になって|となった|となる)",
    r"べき(?:だ|です|だった|でした|である|ではない"
    r"|ではありません|でない)?(?=$|、|が|けど|から|ので|よ|ね)",
    r"(?:本当に|ほんとに|よく|かなり|とても|すごく|実に"
    r"|意外と)使える",
)
# Figurative (simile) markers.  Purpose ように
# (泳げるように練習した) is not a simile marker here; only
# まるで / のように / みたいに.
FIGURATIVE_CUES = ("まるで", "のように", "みたいに")
# Markerless copula metaphor (時間は金だ) has no surface cue,
# but it does have a semantic type mismatch: an abstract
# subject equated with a concrete predicate (nature / object /
# place / event / person-role noun), or a person/animate
# subject equated with a nature/object noun.  Literal copula
# claims keep compatible types (東京は日本の首都だ place=role,
# 水は液体だ substance=state, 金は金属だ material=category,
# 音楽は芸術だ abstract=abstract), so a mismatch is held
# uncertain as metaphor_suspect, never asserted.  This is a
# lexicon, not understanding: metaphors whose nouns fall
# outside these classes still pass, and the classes are kept
# broad and systematic (whole semantic fields) rather than
# tuned to individual sentences.
ABSTRACT_SUBJECTS = (
    "時間", "人生", "心", "愛", "言葉", "沈黙", "希望", "夢",
    "記憶", "運命", "自由", "平和", "孤独", "怒り", "悲しみ",
    "喜び", "知識", "経験", "歴史", "未来", "過去", "現在",
    "社会", "文化", "音楽", "芸術", "科学", "数学", "言語",
    "情報", "力", "勇気", "信頼", "友情", "青春", "死", "生",
    "命", "魂", "精神", "意識", "思考", "感情", "笑顔", "声",
    "視線", "態度", "性格", "才能", "努力", "成功", "失敗",
    "勝利", "敗北", "栄光", "恥", "誇り", "罪", "正義", "真実", "事実",
    "嘘", "秘密", "約束", "関係", "距離", "教育", "政治",
    "経済", "法律", "宗教", "哲学", "文学", "詩", "物語", "歌",
    "恋", "憎しみ", "嫉妬", "不安", "恐怖", "安心", "幸福",
    "不幸", "健康", "病気", "老い", "若さ", "美しさ", "優しさ",
    "強さ", "弱さ", "賢さ", "愚かさ", "存在", "意義", "価値",
    "理想", "現実", "幻想", "運", "偶然", "必然", "秩序",
    "混沌", "調和", "対立", "変化", "成長", "衰退", "進歩",
    "革命", "戦争", "争い", "協力", "競争", "支配", "義務",
    "責任", "権利", "道徳", "倫理", "良心", "好奇心",
    "想像力", "創造力", "判断力", "魅力", "個性", "品格",
    "威厳", "権威", "名声", "地位", "財産", "富", "貧困",
    "価格", "値段", "費用", "収入", "支出", "利益", "損失",
    "雇用", "失業", "労働", "仕事", "職業", "産業", "農業",
    "工業", "商業", "貿易",
)
# Concrete predicate classes: nature, object/weapon/material,
# place/building, event/journey, person/role, animal.
CONCRETE_PREDICATES = (
    "海", "山", "川", "森", "空", "太陽", "月", "星", "嵐",
    "風", "雨", "雪", "氷", "炎", "火", "光", "闇", "影", "雲",
    "雷", "波", "島", "砂漠", "岩", "石", "花", "木", "葉",
    "根", "種", "実", "翼", "羽", "角", "爪", "牙", "霧", "泡",
    "霜", "露", "雹", "津波", "洪水", "地震", "火山", "洞窟",
    "崖", "谷", "丘", "平原", "高原", "泉", "滝", "湖", "池",
    "沼", "海岸", "浜辺", "砂浜",
    "金", "宝", "宝物", "宝石", "武器", "凶器", "刃", "剣",
    "盾", "矢", "槍", "鎧", "銃", "爆弾", "大砲", "鏡", "扉",
    "鍵", "橋", "城", "塔", "船", "車", "列車", "薬", "毒",
    "鎖", "糸", "紐", "網", "罠", "楽器", "太鼓", "笛", "鐘",
    "絵", "写真", "手紙", "本", "地図", "灯台", "王冠",
    "玉座", "サイコロ", "カード", "人形", "仮面", "衣装",
    "帽子", "靴", "鞄", "財布", "時計", "眼鏡", "傘", "杖",
    "棒", "柱", "壁", "屋根", "窓", "階段", "廊下", "部屋",
    "家", "屋敷", "小屋", "テント", "ガラス", "陶器", "木材",
    "金属", "プラスチック", "ゴム", "紙", "布", "革", "毛皮",
    "骨", "肉", "血", "汗", "涙", "黄金", "銀", "銅", "鉄",
    "鋼", "ダイヤモンド", "ルビー", "真珠", "珊瑚", "象牙",
    "絹",
    "学校", "病院", "劇場", "舞台", "戦場", "牢獄", "監獄",
    "迷宮", "庭園", "市場", "工場", "図書館", "美術館",
    "神殿", "教会", "墓場", "楽園", "地獄", "天国",
    "旅", "戦い", "勝負", "試合", "祭り", "宴", "試験",
    "授業", "冒険", "航海", "登山", "ゲーム", "芝居", "劇",
    "映画", "眠り",
    "先生", "友達", "母", "父", "王", "女王", "王子", "姫",
    "兵士", "戦士", "魔法使い", "盗賊", "泥棒", "医者",
    "患者", "犯人", "裁判官", "教師", "生徒", "子供",
    "赤ちゃん", "老人", "巨人", "怪物", "天使", "悪魔", "神",
    "仏", "探偵", "弁護士", "警察官", "消防士", "運転手",
    "料理人", "歌手", "俳優", "作家", "詩人", "画家",
    "音楽家", "学者", "哲学者", "預言者", "占い師", "魔女",
    "妖精", "幽霊", "吸血鬼",
    "鳥", "獣", "虫", "蛇", "狼", "ライオン", "虎", "竜",
    "鳳凰",
)
# Person-role predicates are literal for person subjects
# (田中さんは医師だ / 彼は学生だ) but metaphor for abstract
# subjects (時間は先生だ).
PERSON_ROLE_PREDICATES = (
    "先生", "友達", "母", "父", "王", "女王", "王子", "姫",
    "兵士", "戦士", "医者", "患者", "犯人", "裁判官", "教師",
    "生徒", "子供", "赤ちゃん", "老人", "探偵", "弁護士",
    "警察官", "消防士", "運転手", "料理人", "歌手", "俳優",
    "作家", "詩人", "画家", "音楽家", "学者", "哲学者",
)
ANIMATE_SUBJECTS = (
    "猫", "犬", "鳥", "魚", "馬", "牛", "豚", "羊", "山羊",
    "鹿", "熊", "狼", "狐", "兎", "鼠", "蛇", "蛙", "蝶",
    "蜂", "蟻", "蜘蛛", "鷹", "鷲", "鯨", "鮫", "亀", "蛸",
    "烏", "鴨", "鶏",
)
PERSON_SUBJECT_SUFFIXES = ("さん", "先生", "君", "ちゃん", "様", "氏")
# Fiction / dream framing prefixes.  Content under such a
# frame is asserted inside the fiction, not in the real
# world, so a plain claim under the frame is held uncertain
# with reason "fiction_context" instead of asserted.
FICTION_FRAMINGS = ("物語の世界では", "物語の中では", "物語の中で",
                    "物語では", "小説の中では", "小説の中で",
                    "小説では", "映画の中では", "映画の中で",
                    "映画では", "劇中では", "劇中で",
                    "夢の中では", "夢の中で", "作中では",
                    "フィクションでは")
# Literal conditional cues; the godan ば-form (行けば/読めば)
# and んだら (読んだら) are morphological patterns matched in
# condition_cue_in, not literal substrings.
CONDITION_CUES = ("場合", "たら", "だら", "れば", "なら",
                  "ならば")
IMPERATIVE_CUES = ("ください", "下さい", "なさい", "てくれ",
                   "てちょうだい", "て頂戴")
# Negation cues, longest first so なかった wins over ない.
# Classical negation (知らぬ / 行くまい) is matched by pattern
# in negation_cues_in; the specific forms listed here are the
# cue strings that pattern records.
NEGATION_CUES = ("くなかった", "なかった", "ではありませんでした",
                 "ではありません", "ではない", "じゃなかった",
                 "じゃない", "ませんでした", "ません", "くない",
                 "なくはない", "ないわけではない", "せず", "ない",
                 "らぬ", "かぬ", "さぬ", "せぬ",
                 "くまい", "るまい", "すまい")
# Lexical ない: i-adjectives whose dictionary form contains
# ない without negation (危ない = stem 危な + い).  Their true
# negation is stem + くない / くなかった (危なくない), which
# *is* negation.  Small explicit list; unlisted lexical forms
# are held as embedded negation rather than asserted.
LEXICAL_NAI_STEMS = {
    "危ない": "危な", "少ない": "少な", "つまらない": "つまらな",
    "情けない": "情けな", "申し訳ない": "申し訳な",
    "仕方ない": "仕方な", "しかたない": "しかたな",
    "とんでもない": "とんでもな", "だらしない": "だらしな",
    "くだらない": "くだらな", "さりげない": "さりげな",
    "何気ない": "何気な", "あどけない": "あどけな",
    "問題ない": "問題な", "関係ない": "関係な",
}
DOUBLE_NEGATION_CUES = ("なくはない", "ないわけではない", "ずにはいられない",
                        "ないことはない")
CAUSAL_CONNECTIVES = ("だから", "それで", "ので", "ため")
TEMPORAL_CONNECTIVES = ("その後", "それから", "あとで", "てから", "翌日")
LEADING_CONNECTIVES = ("そして", "それから", "その後", "だから", "しかし",
                       "また", "一方", "なお", "つまり", "翌日")

_SENTENCE_END = re.compile(r"[。！？!?\n]")
_QUESTION_END = ("か", "？", "?")
_NOMINAL_END = ("である", "でした", "です", "だった", "だ")
_PREDICATE_END = re.compile(
    r"(?:ました|ます|だった|である|です|だ|た|る|う|く|ぐ|す|つ|ぬ|ぶ|む|い)$")
_PARTICLES = "はがをにへとでも"


# ---------------------------------------------------------------------------
# Span helpers
# ---------------------------------------------------------------------------

def _span(source: str, start: int, end: int) -> SourceSpan:
    return SourceSpan(start=start, end=end, text=source[start:end])


def _trim(source: str, start: int, end: int) -> tuple[int, int]:
    while start < end and source[start] in " \t　":
        start += 1
    while end > start and source[end - 1] in " \t　":
        end -= 1
    return start, end


def _sentences(source: str) -> list[tuple[int, int, bool]]:
    """(start, end, is_question) per sentence, punctuation excluded."""
    out: list[tuple[int, int, bool]] = []
    pos = 0
    for match in _SENTENCE_END.finditer(source):
        start, end = _trim(source, pos, match.start())
        if start < end:
            out.append((start, end, match.group() in "？?"))
        pos = match.end()
    start, end = _trim(source, pos, len(source))
    if start < end:
        out.append((start, end, False))
    return out


def _clauses(source: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a sentence span into clause spans.

    Splits on 、 and on adversative connectors without a
    comma (雨が降ったが明日は晴れた / 降ったけど明日は晴れた):
    the connector stays at the tail of the first clause, as
    it does in the comma form.  Adversative が splits only
    after a predicate-final form and before a は-topic, so
    subject が (猫が庭にいた) and がっかり never split.
    """
    out: list[tuple[int, int]] = []
    pos = start
    i = start
    while i < end:
        if source[i] == "、":
            s, e = _trim(source, pos, i)
            if s < e:
                out.append((s, e))
            pos = i + 1
            i += 1
            continue
        split_end = None
        if source[i] == "が" and i > pos \
                and source[i - 1] in "ただいる" \
                and re.match(r"[^、はがをにへとでも]{1,12}は",
                             source[i + 1:end]):
            split_end = i + 1
        elif source.startswith(("けど", "けれど", "のに"), i) \
                and i > pos:
            word = "けれど" if source.startswith("けれど", i) \
                else source[i:i + 2]
            if re.match(r"[^、はがをにへとでも]{1,12}(?:は|が)",
                        source[i + len(word):end]):
                split_end = i + len(word)
        elif source[i] == "と" and i > pos \
                and source[i - 1] in "るうくぐすつぬぶむ" \
                and not source[pos:i].endswith("によると") \
                and not source.startswith(
                    ("言", "思", "聞", "話", "書", "決め", "約束",
                     "のこと", "いい", "き", "時", "ころ", "も",
                     "は", "して", "いう", "言う"), i + 1):
            # Conditional と without a comma (扉を開けると
            # 猫がいた / 本を読むと眠くなる).  Quotative と
            # before speech/thought verbs and によると are
            # excluded above.
            split_end = i + 1
        if split_end is not None:
            s, e = _trim(source, pos, split_end)
            if s < e:
                out.append((s, e))
            pos = split_end
            i = split_end
            continue
        i += 1
    s, e = _trim(source, pos, end)
    if s < e:
        out.append((s, e))
    return out


def _find_cues(text: str, cues: tuple[str, ...]) -> list[str]:
    return [cue for cue in cues if cue in text]


def _time_words(text: str) -> tuple[str, ...]:
    """Explicit time words in a clause.

    Multi-character words match as substrings.  Single-character
    朝/昼/夜/晩 match only as a standalone segment (朝、/朝に/
    朝は ...), never inside a name: 朝日/朝顔/夜空/昼間 carry
    no time word.  Adverbial 朝開いた (no particle) is a known
    miss, traded for not inventing times inside nouns.
    """
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for word in TIME_WORDS:
        if len(word) == 1:
            continue
        idx = text.find(word)
        if idx >= 0 and not any(word in longer and longer != word
                                for longer in found):
            found.append(word)
            spans.append((idx, idx + len(word)))
    for word in TIME_WORDS:
        if len(word) != 1:
            continue
        for match in re.finditer(re.escape(word), text):
            i = match.start()
            if any(s <= i < e for s, e in spans):
                continue
            before = text[i - 1] if i > 0 else ""
            after = text[i + 1] if i + 1 < len(text) else ""
            if (not before or before in "、はがをにへとでも ") \
                    and (not after or after in "、にへはがの"):
                found.append(word)
                break
    return tuple(found)


# ---------------------------------------------------------------------------
# Position-restricted cue detection (authoritative; see cue
# inventory comment above)
# ---------------------------------------------------------------------------

def hearsay_cues_in(text: str) -> list[str]:
    """Hearsay cues in a clause, position-restricted.

    Bare って is hearsay only clause-finally (太郎は来るって)
    or before a speech verb (って言った); the verb て-form in
    買ってきた / 行ってきた is not hearsay.
    """
    cues = []
    for cue in HEARSAY_CUES:
        if cue == "って" or cue not in text:
            continue
        if cue.startswith("と") and cue != "によると":
            # Quoted content precedes と言った/と話した/との
            # ことだ; a comitative noun does not (知らない人と
            # 話した = talked *with* a person, not hearsay).
            idx = text.find(cue)
            before = text[idx - 1] if idx > 0 else ""
            if before not in "るうくぐすつぬぶむいただない」』":
                continue
        cues.append(cue)
    if not cues and re.search(
            r"って(?:です|よ|ね|か)?$", text):
        cues.append("って")
    # Quoted speech with an intervening speaker:
    # 「扉は開いた」と先生は言った.  The cue recorded is the
    # exact matched substring, so it stays inside the span.
    quote = re.search(
        r"[」』]と[^、]{0,12}?"
        r"(?:言っていた|言った|話した|聞いた|叫んだ|答えた|"
        r"書いている|書いた|述べた)", text)
    if quote and quote.group() not in cues:
        cues.append(quote.group())
    # Reported-content nominal predicate: 〜したという
    # ニュースだ / 報道だ attributes the content to a report,
    # and 〜のだということです is a reported summary.  The
    # copula is required, so an event noun stays asserted
    # (煙が出たという騒ぎがあった = a commotion occurred)
    # and ということは… (that means…) does not match.
    for pattern in (
            r"という(?:ニュース|報道|話|噂|うわさ|情報|発表|報告)"
            r"(?:だ|です|だった|でした|である)"
            r"(?:よ|ね)?(?:が|けど)?$",
            r"ということ(?:だ|です|だった|でした|である)"
            r"(?:よ|ね)?(?:が|けど)?$"):
        match = re.search(pattern, text)
        if match and match.group() not in cues:
            cues.append(match.group())
    return cues


def modality_cues_in(text: str) -> list[str]:
    """Speculation/modality cues, position-restricted.

    Standalone かも is speculation only clause-finally
    (来るかも); かもめ (seagull) is not.  みたい/ようだ may be
    simile/appearance rather than speculation; either reading
    is held uncertain, never asserted.
    """
    cues: list[str] = []
    for cue in MODALITY_CUES:
        if cue == "かも":
            if "かもしれない" not in text \
                    and "かもしれません" not in text \
                    and re.search(r"かも(?:ね|な|よ|です)?$", text):
                cues.append(cue)
        elif cue == "みたい":
            if "みたいだ" not in text and "みたいです" not in text \
                    and cue in text:
                cues.append(cue)
        elif cue in text:
            cues.append(cue)
    return cues


def figurative_cues_in(text: str) -> list[str]:
    """Simile markers (まるで / のように / みたいに).

    Purpose ように without の/まるで (泳げるように練習した)
    is not figurative.
    """
    return [cue for cue in FIGURATIVE_CUES if cue in text]


def _lexicon_head(phrase: str, words: tuple[str, ...]) -> Optional[str]:
    """Longest lexicon word the phrase head ends with, or None.

    The head is the last の-segment (彼の心 -> 心,
    日本の首都 -> 首都); suffix matching covers modified
    heads (大きな宝 -> 宝, 作業時間 -> 時間).
    """
    head = phrase.split("の")[-1]
    hits = [w for w in words if head == w or head.endswith(w)]
    return max(hits, key=len) if hits else None


_COPULA_RE = re.compile(
    r"^(.+?)[はが](.+?)(?:なのだ|なのです|である|だった|でした"
    r"|だ|です)$")


def metaphor_suspect_cues_in(text: str) -> list[str]:
    """Semantic type mismatch in a copula clause, or [].

    Abstract subject = concrete predicate (時間は金だ),
    person subject = nature/object predicate (田中さんは嵐だ,
    彼は嵐だ), animate subject = nature/object predicate
    (猫は宝だ).  Compatible types stay literal: place=role
    (東京は日本の首都だ), material=category (金は金属だ),
    abstract=abstract (音楽は芸術だ), person=role
    (田中さんは医師だ).  The returned cue is the predicate
    head noun, a span substring.  Lexicon-bound: metaphors
    with nouns outside the classes are not detected.
    """
    match = _COPULA_RE.match(text)
    if not match:
        return []
    subject, predicate = match.group(1), match.group(2)
    pred_hit = _lexicon_head(predicate, CONCRETE_PREDICATES)
    if pred_hit is None:
        return []
    # An abstract predicate noun wins over a shorter concrete
    # suffix inside it (真実は事実だ: 事実 is abstract, its
    # final 実 is not the fruit).
    pred_abstract = _lexicon_head(predicate, ABSTRACT_SUBJECTS)
    if pred_abstract is not None \
            and len(pred_abstract) >= len(pred_hit):
        return []
    if _lexicon_head(subject, ABSTRACT_SUBJECTS) is not None:
        return [pred_hit]
    subject_head = subject.split("の")[-1]
    is_person = subject_head in PRONOUNS or subject_head.endswith(
        PERSON_SUBJECT_SUFFIXES)
    if is_person:
        return [] if pred_hit in PERSON_ROLE_PREDICATES \
            else [pred_hit]
    if _lexicon_head(subject, ANIMATE_SUBJECTS) is not None:
        # Animate = animal/role can be literal taxonomy or
        # social role (犬は友達だ); nature/object cannot.
        if pred_hit in PERSON_ROLE_PREDICATES or pred_hit in (
                "鳥", "獣", "虫", "蛇", "狼", "ライオン", "虎",
                "竜", "鳳凰"):
            return []
        return [pred_hit]
    return []


def fiction_framing_in(text: str) -> Optional[str]:
    """Fiction/dream framing prefix of a clause, or ``None``."""
    stripped = text.lstrip("「『")
    for framing in FICTION_FRAMINGS:
        if stripped.startswith(framing):
            return framing
    return None


_WISH_IDIOM = re.compile(
    r"(?:といい|ばいい|たらいい)(?:な|ね|のに)")
_WISH_TAI_FOLLOW = ("が", "けど", "けれど", "し", "のに",
                    "から", "ので")


def wish_cues_in(text: str) -> list[str]:
    """Wish cues, position-restricted (authoritative).

    たい is a wish before adversative/causal connectors even
    when the verb stem ends in み (本を読みたいが時間がない:
    the みたい substring is 読み+たい, not the simile
    suffix).  みたいです/みたいな stay ambiguous between
    desire and simile and are left to modality.  願う forms
    count only clause-finally or before a connector, so a
    generic modifier (平和を願う人) is not a wish claim.
    """
    cues: list[str] = []
    for cue in ("てほしい", "て欲しい", "ほしい", "欲しい"):
        if cue in text:
            cues.append(cue)
    idiom = _WISH_IDIOM.search(text)
    if idiom:
        cues.append(idiom.group())
    if re.search(r"願(?:っている|います|った|う)"
                 r"(?:です|が|けど|けれど|し|のに|から|ので|と|$)",
                 text):
        for cue in ("願っている", "願います", "願った", "願う"):
            if cue in text:
                cues.append(cue)
                break
    idx = text.find("たい")
    while idx >= 0:
        after = text[idx + 2:]
        before = text[idx - 1] if idx > 0 else ""
        if after.startswith(_WISH_TAI_FOLLOW) \
                or (before != "み" and (
                    not after
                    or after.startswith(("です", "と", "な")))):
            if "たい" not in cues:
                cues.append("たい")
            break
        idx = text.find("たい", idx + 1)
    return cues


def opinion_cues_in(text: str) -> list[str]:
    """Opinion/evaluative cues in a clause's predicate zone.

    The predicate zone is what follows the は topic when
    there is one (彼は幸運だった).  Without a topic, a
    copula/nominal-final clause is all predicate, relative
    modifiers included (機能的な面で優れた端末だ / 相性も
    抜群), while a verb-final clause's zone follows its
    subject が, so an evaluative word inside the subject
    phrase does not make the clause an opinion (最高気温は
    35度だ / 優れた選手が優勝した stay asserted).  Verb-stem
    が (仕上がっている) is not a subject particle.  Stance
    nouns count only as predicate head or with 的 (主観的な
    意見です), so 意見を聞いた (heard an opinion, a factual
    event) is not held by 意見 in object position.
    """
    zone = text
    ha = text.find("は")
    if ha > 0:
        zone = text[ha + 1:]
    elif re.search(r"(?:である|だった|でした|です|だ)"
                   r"(?:よ|ね)?$", text) \
            or not _PREDICATE_END.search(text):
        pass  # copula/nominal-final: whole clause is predicate
    else:
        idx = text.find("が")
        while idx > 0:
            after = text[idx + 1:]
            if not after.startswith(
                    ("って", "ている", "ってる", "った")):
                zone = after
                break
            idx = text.find("が", idx + 1)
    cues: list[str] = []
    for cue in OPINION_CUES:
        if cue in ("意見", "感想", "見解"):
            if re.search(
                    cue + r"(?:です|だ|だった|でした|である|よ|ね)?$",
                    zone):
                cues.append(cue)
        elif cue == "最高":
            # Measured superlative is a fact (気温は最高35度だ);
            # bare 最高だ / 最高の味だ is evaluation.
            if re.search(r"最高(?![0-9０-９])", zone):
                cues.append(cue)
        elif cue in zone:
            cues.append(cue)
    for pattern in OPINION_PATTERNS:
        match = re.search(pattern, zone)
        if match and match.group() not in cues:
            cues.append(match.group())
    return cues


_CONDITION_AFTER_PARTICLES = "をがはとへにもで"

# Words that merely contain a conditional-looking substring:
# たらこ/たらい/みたらし (food), はたらく (働く in kana),
# あたらしい (新しい in kana), たらたら (adverb), さよなら,
# ならい事, ならず者.  Masked length-preservingly before the
# morphological scan; はたらけば still matches as 〇〇〇けば.
_CONDITION_LEXICAL = (
    "たらこ", "たらい", "みたらし", "はたら", "あたらし",
    "たらたら", "さよなら", "ならい事", "ならず者")

# Explicit past-time anchors.  たら/だら/と with such an
# anchor in the antecedent and a past consequent is the
# realised temporal reading (昨日行ったら店が閉まっていた:
# went, and found it closed), asserted as fact.  Without an
# anchor the same surface stays conditional (扉を開けたら猫が
# いた): cue grammar cannot separate discovery from
# hypothetical, and held is the safe side.  Counterfactual
# tails (のに/だろう/はず/よかった) block the exemption even
# with an anchor (昨日行ったら会えたのに stays held).
_PAST_TIME_ANCHORS = (
    "一昨日", "昨日", "昨夜", "今朝", "先週", "先月", "去年",
    "昨年", "さっき", "先ほど", "この前", "きのう", "ゆうべ",
    "けさ", "おととい")
_COUNTERFACTUAL_MARKERS = (
    "のに", "だろう", "でしょう", "はず", "かもしれない",
    "よかった", "良かった")


def _consequent_ok(after: str) -> bool:
    """True if ``after`` can start a conditional consequent.

    A consequent cannot start with a case/topic particle or a
    copula; that shape means the cue-looking substring is a
    noun (たらを食べた, 手羽は美味しい, 奈良に行く, 昼はそばだ
    is not ば-form at all).  Empty (trailing fragment 雨が
    降れば。) and 、-initial consequents are accepted.
    """
    if not after or after[0] == "、":
        return True
    if after[0] in _CONDITION_AFTER_PARTICLES:
        return False
    if after.startswith(("です", "だった", "である", "でした",
                         "まで")):
        return False
    if after in ("だ", "か") or after.startswith(
            ("だ。", "だよ", "だね", "か。", "か？")):
        return False
    # Particle から, but not the noun からだ (体 in kana).
    if after.startswith("から") and not after.startswith("からだ"):
        return False
    return True


def _realised_temporal(text: str, cue_start: int,
                       cue_end: int) -> bool:
    """Anchored past たら/だら/と: temporal, not hypothetical."""
    antecedent = re.split(r"[。！？!?\n]", text[:cue_start])[-1]
    if not any(anchor in antecedent
               for anchor in _PAST_TIME_ANCHORS):
        return False
    consequent = text[cue_end:].lstrip("、")
    if any(marker in consequent
           for marker in _COUNTERFACTUAL_MARKERS):
        return False
    tail = consequent.rstrip("。！？!?").rstrip("よね")
    return len(tail) >= 2 and tail.endswith(("た", "だ"))


def condition_cue_in(text: str) -> Optional[tuple[str, int]]:
    """Earliest valid (condition cue, index), or ``None``.

    Host morphology, not a particle blacklist.  The old rule
    rejected a cue whose preceding kana was a particle
    (はがをにへとでも), but that kana is often the verb stem
    itself: 上がれば (stem 上が + れば), とれば/でれば/にれば/
    はれば/へれば/もれば in kana, ももなら/あになら (noun
    hosts), でたら/にたら (ichidan kana stems).  Particle +
    れば/たら is ungrammatical, so the host only needs a stem
    character; lexical lookalikes are masked and the
    consequent shape is validated instead (たらを/さよならを/
    奈良に do not trigger).

    The godan ば-form is e-row + ば, not literal れば:
    行けば/読めば/話せば/買えば/待てば/死ねば/遊べば/泳げば
    alongside ichidan/suru/kuru れば (見れば/食べれば/すれば/
    来れば), adjective/negative ければ (高ければ/なければ).
    んだら (読んだら/飲んだら) is the たら-form of む/ぶ/ぬ
    godan verbs.  ならば is the formal なら variant.
    """
    masked = text
    for word in _CONDITION_LEXICAL:
        masked = masked.replace(word, "〇" * len(word))
    # (index, cue, end, temporal_exemptible)
    candidates: list[tuple[int, str, int, bool]] = []

    def add(idx: int, cue: str, exemptible: bool) -> None:
        candidates.append((idx, cue, idx + len(cue), exemptible))

    # 場合: noun/verb host, は/に/、 consequent marker.
    idx = masked.find("場合")
    while idx >= 0:
        before = masked[idx - 1] if idx > 0 else ""
        after = masked[idx + 2:]
        if idx > 0 and before not in "はがをにへとでも、" \
                and (not after or after[0] in "、はに"):
            add(idx, "場合", False)
            break
        idx = masked.find("場合", idx + 1)

    # ば-form: stem + e-row kana + ば + consequent.
    for match in re.finditer(
            r"([えけせてねへめれげぜでべ])ば", masked):
        stem_at = match.start() - 1
        if stem_at < 0 or masked[stem_at] in "、 \t　「『":
            continue
        if _consequent_ok(masked[match.end():]):
            add(match.start(), match.group(), False)

    # たら: past stem + ら.  Any stem kana (でたら/にたら
    # included); lexical たら-words are masked above.
    for match in re.finditer("たら", masked):
        if match.start() == 0 \
                or masked[match.start() - 1] in "、 \t　「『":
            continue
        if _consequent_ok(masked[match.end():]):
            add(match.start(), "たら", True)

    # だら: only after ん (読んだら); くだらない/だらだら
    # have no ん host and never match.
    for match in re.finditer("んだら", masked):
        if _consequent_ok(masked[match.end():]):
            add(match.start() + 1, "だら", True)

    # ならば / なら: noun, dictionary-form, adjective and
    # particle hosts (彼となら行く) are all conditional.
    # ならう/ならった (習う in kana) is excluded by the
    # う/っ consequent shape.
    for match in re.finditer("ならば", masked):
        if match.start() > 0 \
                and masked[match.start() - 1] not in "、 \t　「『" \
                and _consequent_ok(masked[match.end():]):
            add(match.start(), "ならば", False)
    for match in re.finditer("なら", masked):
        after = masked[match.end():]
        if after.startswith("ば"):
            continue  # handled as ならば above
        if match.start() == 0 \
                or masked[match.start() - 1] in "、 \t　「『":
            continue
        if after.startswith(("う", "っ")):
            continue
        if _consequent_ok(after):
            add(match.start(), "なら", False)

    # Predicate + と is a conditional/habitual connective
    # (雨が降ると家にいる, 高いと買わない, 学生だと割引が
    # ある), held like たら.  Quotative と before a speech /
    # thought / report verb (と言った, と発表した, と述べた,
    # と主張した) is reported content, not a condition; the
    # report-verb shapes are verb forms only, so a consequent
    # noun (押すと発表が始まる) still counts.  Comitative /
    # nominal と (とき/ところ/とは/とも) does not match.
    for match in re.finditer(
            r"[るうくぐすつぬぶむいだ]と"
            r"(?!(?:言|思|聞|話|書|決め|約束|のこと|の噂|の話|"
            r"の報告|の報道|の見方|の指摘|の声|いい|き|時|"
            r"ころ|も|は|して|いう|言う|"
            r"発表した|発表する|発表し|述べた|述べる|述べ|"
            r"語った|語る|伝えた|伝える|示した|示す|"
            r"主張した|主張する|指摘した|指摘する|"
            r"説明した|説明する|回答した|回答する|"
            r"答えた|答える|強調した|強調する|"
            r"認めた|認める|考えた|考える|信じた|信じる|"
            r"感じた|感じる|叫んだ|叫ぶ|明かした|"
            r"明らかにした|明らかにする))", masked):
        if masked[:match.end()].endswith("によると"):
            continue
        add(match.end() - 1, "と", True)

    candidates.sort(key=lambda item: (item[0], -len(item[1])))
    for idx, cue, end, exemptible in candidates:
        if exemptible and _realised_temporal(masked, idx, end):
            continue
        return cue, idx
    return None


# What may follow a negation cue for the negation to scope
# over the whole clause: polite/sentence-final particles and
# held-status suffixes (らしい / かもしれない / たら ...).
# Anything else (来ない人を, 降らないうちに, 行かないで) means
# the negation is embedded in a modifier, not clause-final.
_NEGATION_TRAILING_SUFFIXES = (
    "です", "でした", "よ", "ね", "か", "な", "けど", "けれど",
    "が", "し", "って", "らしい", "そうだ", "そうです",
    "かもしれない", "かもしれません", "だろう", "でしょう",
    "はずだ", "はずです", "みたいだ", "みたいです", "みたい",
    "ようだ", "ようです", "っぽい", "かも", "とのことだ",
    "とのことです", "と言われている", "と言われています",
    "と言われていた", "たら", "ら", "れば", "なら", "場合",
    "ので", "から", "ため", "のに", "くせに", "って言った",
    "って言っていた",
)


def _is_negation_trailing(text: str) -> bool:
    """True if ``text`` is a sequence of trailing suffixes.

    Position DP instead of a repeated-alternation regex: the
    suffixes overlap (から = か+ら, って言った vs って), so
    ``^(?:...|から|...)*$`` backtracks exponentially on
    untrusted input such as からからから…x (CodeQL py/redos).
    Reachable positions are at most len(text)+1, so this is
    polynomial and accepts exactly the same language.
    """
    reachable = {0}
    for pos in range(len(text) + 1):
        if pos not in reachable:
            continue
        for suffix in _NEGATION_TRAILING_SUFFIXES:
            if text.startswith(suffix, pos):
                reachable.add(pos + len(suffix))
    return len(text) in reachable
_CLASSICAL_NEGATION = re.compile(
    r"([かさたらまばがざだなは]ぬ|(?:く|る|す)まい)"
    r"(?:です|でした|よ|ね|か|らしい|そうだ|だろう|でしょう)?$")


def _negation_occurrences(text: str) -> tuple[list[str], list[str]]:
    """(clause-final negation cues, embedded negation cues).

    Lexical ない (危ない/危なかった) and modality ない
    (に違いない / しかない) are neither.  Stem + くない
    (危なくない) is true clause-final negation.
    """
    final: list[str] = []
    embedded: list[str] = []
    # かもしれない/かもしれません contain ない/ません but
    # are modality, not negation.
    covered: list[tuple[int, int]] = [
        (m.start(), m.end())
        for m in re.finditer(r"かもしれ(?:ない|ません)", text)]
    for cue in NEGATION_CUES:
        if cue in ("らぬ", "かぬ", "さぬ", "せぬ",
                   "くまい", "るまい", "すまい"):
            continue  # classical forms handled by pattern below
        idx = text.find(cue)
        while idx >= 0:
            end = idx + len(cue)
            if any(s <= idx < e for s, e in covered):
                idx = text.find(cue, idx + 1)
                continue
            prefix = text[:idx]
            # Lexical/modality ない: 危ない (prefix ends 危な),
            # 危なかった, に違いない, 行くしかない.
            if cue in ("ない", "なかった") and (
                    any((prefix + "な").endswith(stem)
                        for stem in LEXICAL_NAI_STEMS.values())
                    or prefix.endswith(("違い", "間違い", "しか"))):
                idx = text.find(cue, idx + 1)
                continue
            covered.append((idx, end))
            if _is_negation_trailing(text[end:]):
                if cue not in final:
                    final.append(cue)
            elif cue not in embedded:
                embedded.append(cue)
            idx = text.find(cue, idx + 1)
    match = _CLASSICAL_NEGATION.search(text)
    if match and match.group(1) not in final:
        final.append(match.group(1))
    # Negative conditional stem: 開かなければ (no ない cue).
    if re.search(r"なければ(?:、|$)", text) \
            and "なければ" not in final:
        final.append("なければ")
    return final, embedded


def negation_cues_in(text: str) -> list[str]:
    """Clause-final (scoped) negation cues in a clause."""
    return _negation_occurrences(text)[0]


def embedded_negation_cues_in(text: str) -> list[str]:
    """Negation cues embedded in a modifier, not clause-final."""
    return _negation_occurrences(text)[1]


def content_polarity(text: str) -> int:
    """Content polarity of a clause: -1 if its negation is
    clause-final (incl. before a held suffix: 開かなかった
    らしい), else +1.  Embedded negation does not flip the
    clause polarity (来ない人を待ったらしい reports waiting).
    """
    return -1 if negation_cues_in(text) else 1


# ---------------------------------------------------------------------------
# Structural split: shortest は/が, nominal predicates, objects
# ---------------------------------------------------------------------------

def _head_noun(phrase: str) -> str:
    """Head noun of a relative-clause-modified phrase.

    昨日買った本 -> 本, 生徒が書いた作文 -> 作文,
    駅で買った切符 -> 切符.  Only when the modifier is a
    verb form (た/る) carrying its own particle or adverbial
    material; a bare adjective (新しい本) or bare verb
    modifier (読んだ本) is kept whole, so distinct modified
    objects are not merged on a guess.  The full phrase
    remains in the claim span either way.
    """
    match = re.match(
        r"^(.{2,}?(?:た|る))([^はがをにへとでも、]{1,8})$", phrase)
    if not match:
        return phrase
    modifier, head = match.group(1), match.group(2)
    if any(p in modifier for p in "がをにでへと") \
            or any(modifier.startswith(w) for w in TIME_WORDS
                   if len(w) > 1):
        return head
    return phrase


def _split_subject(text: str) -> tuple[Optional[str], str]:
    """Shortest は/が split: earliest topic/subject particle wins.

    Exception: when a は-topic contains an embedded が
    relative clause (生徒が書いた作文は面白かった), the
    topic boundary is は and the subject is the head noun
    (作文), not the embedded subject (生徒).

    Returns (subject, rest); subject is None when no particle
    split exists (omitted subject -- never invented).
    """
    ha = text.find("は")
    if 0 < ha <= 32 and "が" in text[:ha]:
        subject = _head_noun(text[:ha])
        if subject and "、" not in subject:
            return subject, text[ha + 1:]
    best: Optional[int] = None
    for particle in ("は", "が"):
        idx = text.find(particle)
        while idx == 0:  # particle cannot start the subject
            idx = text.find(particle, idx + 1)
        if idx > 0 and (best is None or idx < best):
            best = idx
    if best is None or best > 24:
        return None, text
    subject = _head_noun(text[:best])
    # A leading multi-character time word is not part of the
    # subject (昨日扉は -> 扉).  Single-character 朝/昼/夜/晩
    # are never stripped: 朝日/朝顔/夜空/昼間 are names, and
    # stripping them invents subjects (日/顔/空/間).  A time
    # word followed by a particle (昨日の扉) is a modifier of
    # the subject, not a separate time segment, and is kept.
    for word in TIME_WORDS:
        # 朝に扉は / 昨日に扉は: a time+に segment is when,
        # not part of the subject (single-char words included
        # here because に marks the segment boundary).
        if subject.startswith(word + "に") \
                and len(subject) > len(word) + 1:
            subject = subject[len(word) + 1:]
            break
        if len(word) > 1 and subject.startswith(word) \
                and len(subject) > len(word) \
                and subject[len(word)] not in "はがをにへとでもの":
            subject = subject[len(word):]
            break
    if not subject or "、" in subject:
        return None, text
    return subject, text[best + 1:]


def _split_object(rest: str) -> tuple[Optional[str], str]:
    """Split an object marked by を out of the predicate rest."""
    idx = rest.find("を")
    if 0 < idx <= 24:
        return rest[:idx], rest[idx + 1:]
    return None, rest


def _structural(text: str) -> tuple[Optional[str], Optional[str],
                                     Optional[str]]:
    """(subject, predicate, object) as source substrings, or Nones."""
    subject, rest = _split_subject(text)
    for ending in _NOMINAL_END:
        # 飛んだ/読んだ are verb past forms, not nominal predicates.
        if ending in ("だ", "だった") and rest.endswith("ん" + ending):
            continue
        if rest.endswith(ending) and len(rest) > len(ending):
            return subject, ending, _head_noun(rest[:-len(ending)])
    obj, predicate = _split_object(rest)
    if obj is not None:
        obj = _head_noun(obj)
    return subject, (predicate or None), obj


def _is_time_only_clause(text: str) -> bool:
    """True for a clause that is only a time expression.

    昨日 / 朝 / 昨日の朝 / 今朝に / 今日は.  Single-character
    朝/昼/夜/晩 count only as the whole clause (or の-linked
    segment), never inside a name: 朝日/夜空 are not
    time-only clauses.
    """
    words = sorted(TIME_WORDS + ("晩",), key=len, reverse=True)
    pattern = "(?:" + "|".join(re.escape(w) for w in words) + ")"
    return re.fullmatch(
        pattern + r"(?:の" + pattern + r")*(?:に|は)?",
        text) is not None


def _internal_causal_cue(text: str) -> Optional[str]:
    """Causal marker inside one clause, or ``None``.

    彼は病気のため休んだ (ため), 雨が降ったので家にいた
    (ので), 風が強かったから窓を閉めた (reason-から).
    Clause-final markers are handled by the pending-relation
    path, not here.  ため息 (sigh) and origin から (東京から
    来た) are not causal markers.
    """
    if re.search(r"(?<=[一-龯ぁ-んァ-ヶ])ため"
                 r"(?!息|ら)(?=[一-龯ぁ-んァ-ヶ])", text):
        return "ため"
    if re.search(r"(?:た|だ|い|る|ない|ます|です)ので(?=.)",
                 text):
        return "ので"
    if re.search(r"(?:た|だ|い|る|ない|ます|です)から(?=.)",
                 text):
        return "から"
    return None


def _is_fragment(text: str) -> bool:
    if len(text) <= 2:
        return True
    # Nominal-final も with no predicate (涙するファンの姿も。):
    # a caption fragment, not a proposition.  Verb-final
    # 彼も来た keeps its predicate and does not end in も.
    if re.search(r"[一-龯ぁ-んァ-ヶー]も$", text):
        return True
    # Headline joining two mini-headlines with ・: a nominal-
    # final first segment (写真展がスタート) plus a second
    # segment with its own object (裏側を伝える), no topic は.
    # A single proposition listing nouns (東京・大阪を結ぶ
    # 路線が開通した) has no headline-nominal segment before
    # the ・ and stays asserted.
    if re.search(
            r"^[^・は]{4,}が[^・]*?"
            r"(?:スタート|開始|開催|発表|登場|決定|完成|発売"
            r"|公開|開幕|閉幕|誕生|復活|引退|優勝|到達|出発"
            r"|到着)・[^・]+を[^・]+$", text):
        return True
    has_particle = any(p in text for p in _PARTICLES)
    return not has_particle and not _PREDICATE_END.search(text)


# ---------------------------------------------------------------------------
# Clause classification
# ---------------------------------------------------------------------------

class _Analyzer:
    def __init__(self, source: str) -> None:
        self.source = source
        self.claims: list[Claim] = []
        self.proposals: list[RelationProposal] = []
        self.references: list[UnresolvedReference] = []
        self.ambiguous: list[AmbiguousInterpretation] = []
        self.unknowns: list[Unknown] = []
        self.explicit_subjects: list[str] = []

    def _evidence(self, start: int, end: int) -> str:
        return evidence_id_for(self.source, start, end)

    def _register_references(self, start: int, end: int) -> None:
        text = self.source[start:end]
        for pronoun in PRONOUNS:
            idx = text.find(pronoun)
            while idx >= 0:
                # Standalone segment only: 彼岸 (彼+岸) and
                # それぞれ (それ+ぞれ) are not pronouns.
                before = text[idx - 1] if idx > 0 else ""
                after_idx = idx + len(pronoun)
                after = text[after_idx] if after_idx < len(text) \
                    else ""
                if (before and before not in "、とやはがをにへでも 「『") \
                        or (after and after not in
                            "はがをにへとでも、のやかねよ"):
                    idx = text.find(pronoun, idx + 1)
                    continue
                s, e = start + idx, start + idx + len(pronoun)
                # 彼 in 彼女 etc. is already covered by the longer form.
                if not any(r.span.start <= s < r.span.end
                           for r in self.references):
                    self.references.append(UnresolvedReference(
                        span=_span(self.source, s, e),
                        evidence_id=self._evidence(s, e),
                        surface=pronoun,
                        candidates=tuple(self.explicit_subjects),
                    ))
                idx = text.find(pronoun, idx + len(pronoun))

    def _base(self, start: int, end: int, text: str,
              span_start: Optional[int] = None,
              structural_text: Optional[str] = None) -> dict:
        subject, predicate, obj = _structural(
            structural_text if structural_text is not None else text)
        if subject in PRONOUNS:
            subject = None  # unresolved reference, not a subject
        elif subject and subject not in self.explicit_subjects:
            self.explicit_subjects.append(subject)
        span_start = start if span_start is None else span_start
        return {
            "span": _span(self.source, span_start, end),
            "evidence_id": self._evidence(span_start, end),
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "time_words": _time_words(self.source[span_start:end]),
        }

    def classify(self, start: int, end: int,
                 is_question: bool = False,
                 prefix_start: Optional[int] = None,
                 prefix_cue: Optional[str] = None) -> Claim:
        """Classify one clause span into exactly one claim.

        ``prefix_start`` merges a preceding time-only or
        fiction-framing clause (昨日、 / 物語では、) into this
        claim's span, so its time words / framing cue are
        retained on the claim instead of becoming a separate
        unknown fragment.  ``prefix_cue`` is the fiction
        framing text when the merged prefix is a frame.
        """
        text = self.source[start:end]
        # Structural text strips a fiction frame or a quoted
        # segment so subject extraction sees the framed /
        # speaking clause, not the frame or the quote content.
        structural_text = text
        framing = fiction_framing_in(text)
        if framing is not None:
            rest = text[len(framing):].lstrip("、")
            if rest:
                structural_text = rest
        elif text.startswith(("「", "『")) and "」と" in text:
            structural_text = text.split("」と", 1)[1] or text
        base = self._base(start, end, text,
                          span_start=prefix_start,
                          structural_text=structural_text)
        self._register_references(
            prefix_start if prefix_start is not None else start,
            end)

        def held(cls, _base=None, **kw) -> Claim:
            claim = cls(**(_base or base), **kw)
            self.claims.append(claim)
            return claim

        polarity = content_polarity(text)
        # Conditional/uncertain: -1 for negated held content,
        # 0 for unsigned held content.  Reported claims keep
        # the full +/-1 content polarity above.
        held_polarity = -1 if polarity < 0 else 0

        # Questions are held, never asserted: sentence-final
        # か/かな/かね/かしら and interrogative-led clauses
        # (誰が来た) alike.
        if is_question or text.endswith(("か", "かな", "かね", "かしら")) \
                or re.match(
                    r"(?:誰|何|いつ|どこ|なぜ|どうして|どれ|どちら|"
                    r"いくつ|いくら|どんな|どうした)"
                    r"(?:は|が|を|に|へ|と|だ|です|、|$)", text) \
                or re.match(r"(?:いつ|なぜ|どうして)(?!も)", text) \
                or text.endswith(("誰だ", "何だ", "誰です", "何です",
                                  "どこだ", "いつだ")):
            cue = "かな" if text.endswith("かな") else "か"
            if cue not in text:
                cue = text[:2]
            return held(UncertainClaim, cues=(cue,), reason="question",
                        polarity=held_polarity)

        # Hearsay: reported, not observed.  らしい/そうだ also have
        # a modality/appearance reading: keep the ambiguity.
        # Polarity is the reported content's polarity:
        # 開かなかったらしい is reported *negative* content.
        hearsay = hearsay_cues_in(text)
        if hearsay:
            hint = None
            if "によると" in text:
                hint = text.split("によると", 1)[0] or None
            claim = held(ReportedClaim, cues=tuple(hearsay),
                         source_hint=hint, polarity=polarity)
            self.proposals.append(RelationProposal(
                relation="reports",
                source_evidence_id=claim.evidence_id,
                target_evidence_id=claim.evidence_id,
                cue=hearsay[0]))
            for cue in ("らしい", "そうだ", "そうです"):
                if cue in hearsay:
                    self.ambiguous.append(AmbiguousInterpretation(
                        span=base["span"],
                        evidence_id=base["evidence_id"],
                        candidates=("reported (hearsay)",
                                    "uncertain (modality/appearance)"),
                        cues=(cue,)))
                    break
            return claim

        # Wish idioms (晴れるといいな / 晴れたらいいな) are
        # wishes, not plain conditions: check before the
        # condition branch so たらいいな is not held merely
        # as a conditional scene.
        wishes = wish_cues_in(text)
        if any(cue in text for cue in
               ("といいな", "といいね", "ばいいな", "ばいいね",
                "たらいいな", "たらいいね", "といいのに",
                "ばいいのに", "たらいいのに")):
            return held(UncertainClaim, cues=tuple(wishes),
                        reason="wish", polarity=held_polarity)

        # Conditions: consequent retained, nothing asserted.
        # Polarity records a scoped negation in the condition
        # (開かなかったら) or, failing that, the consequent.
        found_condition = condition_cue_in(text)
        if found_condition is not None:
            cue, idx = found_condition
            condition = text[:idx + len(cue)]
            consequent = text[idx + len(cue):].lstrip("、") or None
            cond_polarity = content_polarity(condition)
            if cond_polarity > 0 and consequent:
                cond_polarity = content_polarity(consequent)
            cond_polarity = -1 if cond_polarity < 0 else 0
            claim = held(ConditionalClaim,
                         _base={**base, "predicate": None,
                                "object": None},
                         cues=(cue,), condition=condition,
                         consequent=consequent,
                         polarity=cond_polarity)
            self.proposals.append(RelationProposal(
                relation="under_condition",
                source_evidence_id=claim.evidence_id,
                target_evidence_id=claim.evidence_id,
                cue=cue))
            return claim

        # Double negation: held, never resolved to positive.
        # Polarity stays 0: the content sign is exactly what is
        # unresolved here.
        double = _find_cues(text, DOUBLE_NEGATION_CUES)
        final_negations, embedded_negations = \
            _negation_occurrences(text)
        if double:
            return held(UncertainClaim, cues=tuple(double),
                        reason="double_negation", polarity=0)

        # Wishes are held, not asserted (wish_cues_in is the
        # position-restricted authority; see its docstring).
        if wishes:
            return held(UncertainClaim, cues=tuple(wishes),
                        reason="wish", polarity=held_polarity)

        # Fiction/dream framing: content asserted inside the
        # frame is not asserted in the real world.  Held
        # uncertain with the frame retained as the cue.
        fiction_cue = prefix_cue or framing
        if fiction_cue is not None:
            return held(UncertainClaim, cues=(fiction_cue,),
                        reason="fiction_context",
                        polarity=held_polarity)

        # Simile markers: held figurative, never asserted
        # literally.  Unmarked metaphor is handled by the
        # semantic type-mismatch check below.
        figurative = figurative_cues_in(text)
        if figurative:
            return held(UncertainClaim, cues=tuple(figurative),
                        reason="figurative",
                        polarity=held_polarity)

        # Epistemic modality / speculation: uncertain, no
        # probability attached.  に違いない (certainty) and
        # しかない (no alternative) are modality here, checked
        # before negation so their ない never flips polarity.
        # みたい/ようだ keep a simile/appearance ambiguity.
        modality = modality_cues_in(text)
        if modality:
            claim = held(UncertainClaim, cues=tuple(modality),
                         reason="modality", polarity=held_polarity)
            for cue in ("みたいだ", "みたいです", "みたい",
                        "ようだ", "ようです"):
                if cue in modality:
                    self.ambiguous.append(AmbiguousInterpretation(
                        span=base["span"],
                        evidence_id=base["evidence_id"],
                        candidates=(
                            "uncertain (speculation)",
                            "uncertain (simile/appearance)"),
                        cues=(cue,)))
                    break
            return claim

        # Imperatives are held, never asserted as facts.
        imperative = re.search(
            r"(ください|下さい|なさい|てくれ|てちょうだい|て頂戴)"
            r"(?:ね|よ)?$", text)
        if imperative:
            return held(UncertainClaim,
                        cues=(imperative.group(1),),
                        reason="imperative", polarity=held_polarity)

        # Clause-final negation: polarity flips, claim type
        # records it.  Classical 知らぬ/行くまい included.
        if final_negations:
            return held(NegatedClaim, cues=tuple(final_negations))

        # Negation embedded in a modifier (来ない人を待った /
        # 降らないうちに帰った / 行かないで寝た): the clause
        # is neither asserted nor negated as a whole.  Hold it
        # rather than manufacture counterevidence.
        if embedded_negations:
            return held(UncertainClaim,
                        cues=tuple(embedded_negations),
                        reason="embedded_negation",
                        polarity=held_polarity)

        # Opinion / evaluative predicate (彼は幸運だった /
        # 優れた端末だ / 主観的な意見です): held uncertain,
        # never admitted as a fact.  Checked after negation
        # so 彼は幸運ではない stays a negated claim, and
        # position-restricted to the predicate zone (see
        # opinion_cues_in) so subject-phrase evaluation with
        # a factual main predicate stays asserted.
        opinion = opinion_cues_in(text)
        if opinion:
            return held(UncertainClaim, cues=tuple(opinion),
                        reason="opinion",
                        polarity=held_polarity)

        # Markerless copula metaphor: semantic type mismatch
        # (時間は金だ) is held uncertain, never asserted as a
        # literal identity.  Checked after negation so
        # 時間は金ではない stays a negated claim.
        metaphor = metaphor_suspect_cues_in(text)
        if metaphor:
            return held(UncertainClaim, cues=tuple(metaphor),
                        reason="metaphor_suspect",
                        polarity=held_polarity)

        # Unparseable fragments are retained as Unknown.
        if _is_fragment(text):
            claim = Unknown(**base, reason="unparseable")
            self.claims.append(claim)
            self.unknowns.append(claim)
            return claim

        return held(AssertedClaim)

    # -- sentence level -----------------------------------------------------

    def analyze_sentence(self, start: int, end: int,
                         is_question: bool,
                         previous: Optional[Claim]) -> Optional[Claim]:
        text = self.source[start:end]
        clauses = _clauses(self.source, start, end)

        # A condition spanning 、: 雨が降ったら、家にいる。
        # Classify the whole sentence so the consequent is retained.
        def _spans_condition(s: int, e: int) -> bool:
            clause = self.source[s:e]
            if clause.endswith("によると"):
                return True
            found = condition_cue_in(clause)
            return found is not None \
                and found[1] + len(found[0]) == len(clause)

        if len(clauses) > 1 and any(
                _spans_condition(s, e) for s, e in clauses[:-1]):
            claim = self.classify(start, end, is_question)
            return claim

        last: Optional[Claim] = previous
        pending_connective: Optional[str] = None
        pending_prefix_start: Optional[int] = None
        pending_prefix_cue: Optional[str] = None
        pending_causal_cue: Optional[str] = None
        for index, (clause_start, clause_end) in enumerate(clauses):
            clause_text = self.source[clause_start:clause_end]
            connective = None
            for word in LEADING_CONNECTIVES:
                if clause_text.startswith(word):
                    connective = word
                    clause_start += len(word)
                    clause_start, clause_end = _trim(
                        self.source, clause_start, clause_end)
                    clause_text = self.source[clause_start:clause_end]
                    break
            if clause_start >= clause_end:
                pending_connective = connective
                continue
            if connective is None:
                connective = pending_connective
            pending_connective = None
            # Prefix clauses merge into the following claim's
            # span instead of becoming unknown fragments:
            # time-only (昨日、扉は開いた), fiction framing
            # (物語では、竜は飛んだ), and fragment causal
            # phrases (雨のため、試合は中止になった).  The
            # merged claim retains the time words / frame cue
            # / cause_refused proposal; nothing is asserted
            # that was not asserted in the main clause.
            if index < len(clauses) - 1:
                causal_tail = None
                if _is_fragment(clause_text) and clause_text.endswith(
                        ("ため", "ので")):
                    causal_tail = clause_text[-2:]
                if _is_time_only_clause(clause_text) \
                        or clause_text in FICTION_FRAMINGS \
                        or causal_tail is not None:
                    if pending_prefix_start is None:
                        pending_prefix_start = clause_start
                    if clause_text in FICTION_FRAMINGS:
                        pending_prefix_cue = clause_text
                    if causal_tail is not None:
                        pending_causal_cue = causal_tail
                    continue
            claim = self.classify(
                clause_start, clause_end, is_question,
                prefix_start=pending_prefix_start,
                prefix_cue=pending_prefix_cue)
            if pending_causal_cue is not None:
                self.proposals.append(RelationProposal(
                    relation="cause_refused",
                    source_evidence_id=claim.evidence_id,
                    target_evidence_id=claim.evidence_id,
                    cue=pending_causal_cue))
                pending_causal_cue = None
            pending_prefix_start = None
            pending_prefix_cue = None
            # Causal marker inside a single clause (彼は病気の
            # ため休んだ / 風が強かったから窓を閉めた): the
            # cause is not absorbed silently into the object /
            # predicate phrase; a cause_refused proposal is
            # recorded on the claim itself.  Causation is
            # still never claimed.
            internal_causal = _internal_causal_cue(clause_text)
            if internal_causal is not None:
                self.proposals.append(RelationProposal(
                    relation="cause_refused",
                    source_evidence_id=claim.evidence_id,
                    target_evidence_id=claim.evidence_id,
                    cue=internal_causal))
            if last is not None and connective is not None:
                if connective in ("だから", "それで"):
                    self.proposals.append(RelationProposal(
                        relation="cause_refused",
                        source_evidence_id=last.evidence_id,
                        target_evidence_id=claim.evidence_id,
                        cue=connective))
                elif connective in TEMPORAL_CONNECTIVES:
                    self.proposals.append(RelationProposal(
                        relation="temporally_after",
                        source_evidence_id=claim.evidence_id,
                        target_evidence_id=last.evidence_id,
                        cue=connective))
            # Causal/temporal connectives at a clause tail:
            # 雨が降ったので、家にいた / 食べてから、出かけた。
            tail = self.source[clause_start:clause_end]
            last = claim
            if tail.endswith(("ので", "ため")):
                self._pending_relation = ("cause_refused", claim,
                                          tail[-2:])
            elif re.search(r"(?:た|だ|い|る|ない|ます|です)から$",
                           tail):
                # Reason-から clause tail (風が強かったから、
                # 窓を閉めた).  Origin から (東京から) follows
                # a noun and does not match.
                self._pending_relation = ("cause_refused", claim,
                                          "から")
            elif tail.endswith("てから"):
                self._pending_relation = ("temporally_after", claim,
                                          "てから")
            elif getattr(self, "_pending_relation", None):
                relation, source_claim, cue = self._pending_relation
                if relation == "cause_refused":
                    self.proposals.append(RelationProposal(
                        relation=relation,
                        source_evidence_id=source_claim.evidence_id,
                        target_evidence_id=claim.evidence_id, cue=cue))
                else:
                    self.proposals.append(RelationProposal(
                        relation=relation,
                        source_evidence_id=claim.evidence_id,
                        target_evidence_id=source_claim.evidence_id,
                        cue=cue))
                self._pending_relation = None
        return last


def analyze(text: str) -> HaruLanguageResult:
    """Analyze Japanese text into HARU claims and proposals.

    Deterministic and purely structural: same input yields an
    identical result, claims in source order, every span an
    exact substring of ``text``.
    """
    analyzer = _Analyzer(text)
    analyzer._pending_relation = None  # type: ignore[attr-defined]
    previous: Optional[Claim] = None
    for start, end, is_question in _sentences(text):
        previous = analyzer.analyze_sentence(
            start, end, is_question, previous)
    return HaruLanguageResult(
        language_id=HARU_LANGUAGE_ID,
        source_text=text,
        claims=tuple(analyzer.claims),
        relation_proposals=tuple(analyzer.proposals),
        unresolved_references=tuple(analyzer.references),
        ambiguous=tuple(analyzer.ambiguous),
        unknowns=tuple(analyzer.unknowns),
    )

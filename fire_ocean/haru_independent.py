"""HARU independent checker: a second, separate opinion.

Why this exists: the validation gate (``haru_gate``) re-checks a
language result largely by recomputing it with the same layer-1 /
layer-2 code that produced it (``haru_language.analyze`` /
``haru_structure.organize``) and by calling that code's cue
helpers.  That catches tampering, but it cannot catch a
*common-cause* failure: if the shared cue grammar has a blind
spot (a hearsay/speculation/wish/conditional/fiction cue it does
not recognise, a span trimmed so the cue falls outside), the
producer and the recomputation agree on the wrong answer and the
gate PASSes a held claim as plainly asserted.

This module is the deliberately redundant second implementation.
Import boundary (enforced by a test that parses this file's
imports): it must NOT import ``haru_language`` or
``haru_structure`` -- not their cue lists, not their helpers, not
``analyze``/``organize``.  Importing the plain data classes from
``haru_types`` is allowed (they carry no classification logic).
Everything else here -- cue inventories, position rules, the
evidence-id formula -- is re-derived from the specification in
``docs/haru.md`` / the ``haru_types`` docstrings and written
separately, in a simpler style, so that a bug in the main grammar
is unlikely to be duplicated here in the same place.

What it checks, from the raw source text and the result object
alone:

- span integrity: every span is the exact raw substring at its
  offsets, and subject/predicate/object/condition/consequent/
  source_hint/cues/time_words are substrings of their span;
- evidence ids recomputed from the spec formula
  ``"ev:" + sha256(f"{start}:{end}\\n{source_text}")[:16]``;
- kind/modality/polarity consistency against its own table, and
  the claim's Python type matching its kind;
- held-cue discipline: an asserted/negated claim's span must not
  contain hearsay, speculation, wish, conditional, fiction/quote
  framing, question, figurative, imperative, double-negation or
  non-actualised-modality cues (obligation / prohibition /
  advice / necessity / plan / intention / forecast / attributed
  assessment: the event is presented as ought-to, intended or
  expected, not as having happened; own cue lists,
  position-aware -- see below); a negated
  claim must carry clause-final negation; a reported claim must
  carry a hearsay/quote cue; a conditional claim must carry a
  conditional cue and no wish/hearsay upgrade; an uncertain claim
  must carry some recognisable held cue, else UNVERIFIED;
- trimmed-framing discipline: framing that sits immediately
  outside an asserted/negated span in the same sentence (a
  fiction/hearsay/conditional prefix clause, an unmatched quote
  opening, a held cue or speech attribution glued to the span's
  end) still scopes over the span and FAILs it.  This is the
  span-trimming blind spot: dropping ``物語では、`` or a trailing
  ``らしい`` from the span does not make the remainder asserted.

Position awareness (precision, so clean claims are not failed):
cues count where they grammatically scope, not as bare
substrings.  ``買ってきた`` (verb te-form) is not clause-final
hearsay ``って``; ``かもめ`` is not speculation ``かも``;
``たらこ``/``さよなら`` are not conditionals; lexical ``危ない``/
``少ない`` is not negation (``危なくない`` is); wish ``読みたい``
is not speculation ``みたいだ`` (the ``みたい`` substring spans
the verb stem ``読み`` + ``たい``; speculation needs the copula
or a dictionary-form host, wish is clause-final ``たい``);
purpose ``泳げるように練習した`` is not simile ``嵐のように``
(only ``のように``/``みたいに``/``まるで`` are figurative);
embedded attributive ``読みたい本`` is not a clause-final wish.

Decision semantics match the gate: PASS / FAIL / HOLD (unknown
or ambiguous/unresolved material, or no claims) / UNVERIFIED
(the check could not be run, e.g. malformed input or an
uncertain claim with no recognisable held cue) / NA (a sub-check
does not apply).  Overall: FAIL > HOLD > UNVERIFIED > PASS.
The checker never raises on malformed objects.

Honest limits: this is still a closed surface-cue grammar over
Japanese strings, written from the same specification as the
main layer.  It removes the *shared-code* common cause, not the
*shared-spec* one: a construction neither grammar knows about
can still pass both.  A PASS means "no held cue this checker
recognises scopes over a plain claim", not "the claim is true".
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypeGuard

from .haru_types import (
    AssertedClaim,
    ConditionalClaim,
    NegatedClaim,
    ReportedClaim,
    UncertainClaim,
    Unknown,
)

PASS = "PASS"
FAIL = "FAIL"
UNVERIFIED = "UNVERIFIED"
HOLD = "HOLD"
NA = "NA"

# The language-layer id from the spec; a literal here, not an
# import, so a renamed id upstream is caught rather than followed.
_EXPECTED_LANGUAGE_ID = "haru-language-v1"

# Own kind table, from the spec: kind -> (claim type, modality,
# allowed polarities).
_KIND_TABLE = {
    "asserted": (AssertedClaim, "asserted", {1}),
    "negated": (NegatedClaim, "asserted", {-1}),
    "reported": (ReportedClaim, "reported", {-1, 1}),
    "conditional": (ConditionalClaim, "conditional", {-1, 0}),
    "uncertain": (UncertainClaim, "uncertain", {-1, 0}),
    "unknown": (Unknown, "held", {0}),
}


@dataclass(frozen=True)
class IndependentCheck:
    """One independently falsifiable check (gate-shaped)."""

    name: str
    status: str  # PASS | FAIL | UNVERIFIED | HOLD | NA
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class IndependentReport:
    """Independent-checker decision plus every check behind it."""

    decision: str  # PASS | FAIL | UNVERIFIED | HOLD
    checks: tuple[IndependentCheck, ...]

    @property
    def counts(self) -> dict[str, int]:
        counts = {PASS: 0, FAIL: 0, UNVERIFIED: 0, HOLD: 0, NA: 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        counts["total"] = len(self.checks)
        counts["applicable"] = len(self.checks) - counts[NA]
        return counts

    def check(self, name: str) -> IndependentCheck | None:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "counts": self.counts,
            "checks": [c.to_dict() for c in self.checks],
        }


def _report(checks: Iterable[IndependentCheck]) -> IndependentReport:
    checks = tuple(checks)
    statuses = {c.status for c in checks}
    if FAIL in statuses:
        decision = FAIL
    elif HOLD in statuses:
        decision = HOLD
    elif UNVERIFIED in statuses:
        decision = UNVERIFIED
    else:
        decision = PASS
    return IndependentReport(decision=decision, checks=checks)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _evidence_id(source_text: str, start: int, end: int) -> str:
    """Spec formula, reimplemented: hash of offsets + full source."""
    digest = hashlib.sha256(
        f"{start}:{end}\n{source_text}".encode()).hexdigest()
    return f"ev:{digest[:16]}"


# ---------------------------------------------------------------------------
# Own cue inventories (from the spec, position rules below)
# ---------------------------------------------------------------------------

# Fiction / dream framing: content under the frame is asserted
# inside the fiction, not in the real world.
_FICTION_MARKERS = (
    "物語の世界では", "物語の中では", "物語の中で", "物語では",
    "小説の中では", "小説の中で", "小説では",
    "映画の中では", "映画の中で", "映画では",
    "劇中では", "劇中で", "夢の中では", "夢の中で",
    "作中では", "フィクションでは",
)

# Hearsay phrases that scope wherever they appear in the clause.
_HEARSAY_PHRASES = (
    "によると", "と言われている", "と言われています",
    "と言われていた", "と言われ", "とのことだ", "とのことです",
    "とのこと", "との噂", "との話",
    "と言っていた", "と言った", "と話した", "と聞いた", "と述べた",
    "って言っていた", "って言った", "って聞いた", "って言う",
)
# Hearsay only clause-finally (before an adversative tail):
# って as a verb te-form (買ってきた) must not match.
_HEARSAY_FINAL = ("んだって", "そうです", "そうだ", "らしい",
                  "だって", "って",
                  # Reported-content nominal predicate and
                  # reported summary, clause-final only: an
                  # event noun (という騒ぎがあった) and
                  # ということは… do not match.
                  "というニュースです", "というニュースだ",
                  "という報道です", "という報道だ",
                  "という話です", "という話だ",
                  "という噂です", "という噂だ",
                  "ということでした", "ということだった",
                  "ということです", "ということだ")

_SPECULATION_PHRASES = (
    # Speculation adverbs scope clause-wide; a clause-final
    # inventory alone misses おそらく彼は知っている.
    "おそらく", "恐らく", "たぶん", "多分",
    "もしかすると", "もしかしたら",
    "ひょっとすると", "ひょっとしたら", "きっと",
    "かもしれません", "かもしれない", "に間違いない", "に違いない",
    "可能性がある", "恐れがあります", "恐れがある", "恐れがあった",
    "おそれがある", "しかありません", "しかない",
    "と思われる", "と思う", "って思う",
    # Hypothetical-projection frames (このままでは…しまう).
    "このままでは", "このままいくと", "この調子では",
)
_SPECULATION_FINAL = (
    "でしょう", "だろう", "はずです", "はずだ", "はずだった",
    "ようです", "ようだった", "ようだ", "っぽかった", "っぽい",
    "かもね", "かもよ", "かもな", "かも",
)

_WISH_PHRASES = (
    "たらいいのに", "ればいいのに", "たらいいな", "ればいいな",
    "といいな", "といいね", "ばいいのに",
    "てほしい", "て欲しい",
)
_WISH_FINAL = (
    "願っている", "願います", "願った", "願う",
    "ほしいです", "欲しいです", "ほしいな", "欲しいな",
    "ほしい", "欲しい",
    "たくなった", "たくない", "たかった", "たいです",
    "たいな", "たいね", "たい",
)

_DOUBLE_NEGATION = (
    "ないわけではない", "ずにはいられない", "ないことはない",
    "なくはない",
)

# Clause-final negation, longest first.  Classical らぬ/行くまい
# forms included; lexical-ない adjectives are masked before this.
_NEGATION_FINAL = (
    "ではありませんでした", "ではありません", "ではない",
    "じゃなかった", "じゃない", "くなかった", "なかった",
    "ませんでした", "ません", "くない", "ない",
    "らぬ", "かぬ", "さぬ", "せぬ", "くまい", "るまい", "すまい",
)

# i-adjectives whose dictionary form contains ない without
# negation.  Their real negation is stem + くない (危なくない),
# which contains no lexical form as a substring and still counts.
_LEXICAL_NAI = (
    "申し訳ない", "とんでもない", "つまらない", "情けない",
    "だらしない", "くだらない", "さりげない", "何気ない",
    "あどけない", "仕方ない", "しかたない", "問題ない",
    "関係ない", "危ない", "少ない",
)

_FIGURATIVE = ("まるで", "のように", "みたいに")

# Markerless copula metaphor, from the spec's semantic-type
# rule, reimplemented with this checker's own inventories:
# an abstract subject equated with a concrete predicate
# (時間は金だ), or a person/animate subject equated with a
# nature/object predicate (田中さんは嵐だ), is held material,
# not a literal identity.  Compatible types (東京は日本の
# 首都だ, 金は金属だ, 音楽は芸術だ, 田中さんは医師だ) are not.
_ABSTRACT_NOUNS = frozenset(
    "時間 人生 心 愛 言葉 沈黙 希望 夢 記憶 運命 自由 平和 "
    "孤独 怒り 悲しみ 喜び 知識 経験 歴史 未来 過去 現在 "
    "社会 文化 音楽 芸術 科学 数学 言語 情報 力 勇気 信頼 "
    "友情 青春 死 命 魂 精神 意識 思考 感情 笑顔 声 視線 "
    "態度 性格 才能 努力 成功 失敗 勝利 敗北 栄光 恥 誇り "
    "罪 正義 真実 事実 嘘 秘密 約束 関係 距離 教育 政治 経済 "
    "法律 宗教 哲学 文学 詩 物語 歌 恋 不安 恐怖 幸福 健康 "
    "病気 老い 若さ 存在 意義 価値 理想 現実 幻想 運 秩序 "
    "混沌 調和 変化 成長 進歩 革命 戦争 協力 競争 支配 "
    "義務 責任 権利 道徳 倫理 良心 好奇心 想像力 創造力 "
    "魅力 個性 品格 威厳 権威 名声 地位 財産 富 貧困 価格 "
    "費用 収入 支出 利益 損失 雇用 労働 仕事 職業 産業 "
    "農業 工業 商業 貿易".split())
_CONCRETE_NOUNS = frozenset(
    "海 山 川 森 空 太陽 月 星 嵐 風 雨 雪 氷 炎 火 光 闇 "
    "影 雲 雷 波 島 砂漠 岩 石 花 木 葉 根 種 実 翼 羽 角 "
    "爪 牙 霧 泡 霜 露 津波 洪水 地震 火山 洞窟 崖 谷 丘 "
    "平原 泉 滝 湖 池 沼 海岸 砂浜 金 宝 宝物 宝石 武器 "
    "凶器 刃 剣 盾 矢 槍 鎧 銃 爆弾 大砲 鏡 扉 鍵 橋 城 塔 "
    "船 車 列車 薬 毒 鎖 糸 紐 網 罠 楽器 太鼓 笛 鐘 絵 "
    "写真 手紙 本 地図 灯台 王冠 玉座 サイコロ カード 人形 "
    "仮面 衣装 帽子 靴 鞄 財布 時計 眼鏡 傘 杖 棒 柱 壁 "
    "屋根 窓 階段 廊下 部屋 家 屋敷 小屋 テント ガラス "
    "陶器 木材 金属 プラスチック ゴム 紙 布 革 毛皮 骨 肉 "
    "血 汗 涙 黄金 銀 銅 鉄 鋼 ダイヤモンド ルビー 真珠 "
    "珊瑚 象牙 絹 学校 病院 劇場 舞台 戦場 牢獄 監獄 迷宮 "
    "庭園 市場 工場 図書館 美術館 神殿 教会 墓場 楽園 "
    "地獄 天国 旅 戦い 勝負 試合 祭り 宴 試験 授業 冒険 "
    "航海 登山 ゲーム 芝居 劇 映画 眠り 先生 友達 母 父 "
    "王 女王 王子 姫 兵士 戦士 魔法使い 盗賊 泥棒 医者 "
    "患者 犯人 裁判官 教師 生徒 子供 赤ちゃん 老人 巨人 "
    "怪物 天使 悪魔 神 仏 探偵 弁護士 警察官 消防士 "
    "運転手 料理人 歌手 俳優 作家 詩人 画家 音楽家 学者 "
    "哲学者 預言者 占い師 魔女 妖精 幽霊 吸血鬼 鳥 獣 虫 "
    "蛇 狼 ライオン 虎 竜 鳳凰".split())
_ROLE_NOUNS = frozenset(
    "先生 友達 母 父 王 女王 王子 姫 兵士 戦士 医者 患者 "
    "犯人 裁判官 教師 生徒 子供 赤ちゃん 老人 探偵 弁護士 "
    "警察官 消防士 運転手 料理人 歌手 俳優 作家 詩人 画家 "
    "音楽家 学者 哲学者".split())
_ANIMAL_NOUNS = frozenset(
    "猫 犬 鳥 魚 馬 牛 豚 羊 山羊 鹿 熊 狼 狐 兎 鼠 蛇 蛙 "
    "蝶 蜂 蟻 蜘蛛 鷹 鷲 鯨 鮫 亀 蛸 烏 鴨 鶏 獣 虫 "
    "ライオン 虎 竜 鳳凰".split())
_PERSON_PRONOUNS = frozenset(
    ("彼", "彼女", "彼ら", "彼女ら"))


def _noun_head(phrase: str, nouns: frozenset) -> str | None:
    head = phrase.rsplit("の", 1)[-1]
    matches = [n for n in nouns if head.endswith(n)]
    return max(matches, key=len) if matches else None


def _metaphor_suspect(core: str) -> str | None:
    """Predicate noun of a type-mismatched copula, or None."""
    match = re.fullmatch(
        r"(.+?)[はが](.+?)(?:なのだ|なのです|である|だった"
        r"|でした|だ|です)", core)
    if not match:
        return None
    subject, predicate = match.group(1), match.group(2)
    pred = _noun_head(predicate, _CONCRETE_NOUNS)
    if pred is None:
        return None
    # Abstract predicate noun beats a shorter concrete suffix
    # inside it (真実は事実だ).
    pred_abstract = _noun_head(predicate, _ABSTRACT_NOUNS)
    if pred_abstract is not None and len(pred_abstract) >= len(pred):
        return None
    if _noun_head(subject, _ABSTRACT_NOUNS) is not None:
        return pred
    subject_head = subject.rsplit("の", 1)[-1]
    if subject_head in _PERSON_PRONOUNS or subject_head.endswith(
            ("さん", "先生", "君", "ちゃん", "様", "氏")):
        return None if pred in _ROLE_NOUNS else pred
    if _noun_head(subject, _ANIMAL_NOUNS) is not None:
        if pred in _ROLE_NOUNS or pred in _ANIMAL_NOUNS:
            return None
        return pred
    return None
_IMPERATIVE_FINAL = ("てちょうだい", "てください", "て下さい",
                     "なさい", "てくれ")

# Non-actualised modality, clause-final only: the predicate
# presents its event as obligation / prohibition / advice /
# necessity (べきだ, なければならない, てはいけない,
# ほうがいい, 必要がある), as plan / intention / forecast
# (予定だ, つもりだ, 見込みだ, 見通しだ, 予想だ, する計画だ),
# or as an attributed assessment rather than a directly
# asserted fact (とみられる, とされる, と考えられる).  None
# of these asserts that the event happened or holds, in any
# domain, so a plain asserted/negated claim carrying one is a
# common-cause blind spot.  Position is what keeps precision:
# the same nouns inside a larger noun phrase (予定表は壁に
# ある, 結果は予想外だ, そのつもりはなかった) are not
# clause-final and do not match.  A conditional consequent
# (降ったら行くべきだ) and a reported obligation stay in
# their own kinds; only plain claims are failed for this.
_NON_ACTUALISED_NOUNS = ("予定", "つもり", "見込み", "見通し",
                         "予想", "予報")
_NON_ACTUALISED_FINAL = (
    "なければなりません", "なければならない",
    "なくてはなりません", "なくてはならない",
    "なくてはいけません", "なくてはいけない",
    "ねばなりません", "ねばならない",
    "ざるを得ません", "ざるを得ない",
    "てはいけません", "てはいけない",
    "ではいけません", "ではいけない",
    "てはなりません", "てはならない",
    "ではなりません", "ではならない",
    "てはだめです", "てはだめだ", "てはダメです", "てはダメだ",
    "ではだめです", "ではだめだ", "ではダメです", "ではダメだ",
    "ことになっています", "ことになっている",
    "ことになりました", "ことになった",
    "必要がありません", "必要がありませんでした",
    "必要があります", "必要がある",
    "必要でした", "必要です", "必要だった", "必要だ",
    "ほうがよかった", "方がよかった",
    "ほうがいいです", "方がいいです",
    "ほうがいい", "方がいい", "ほうがよい", "方がよい",
    "べきではありません", "べきではない", "べきでない",
    "べきでした", "べきです", "べきだった", "べきだ",
    "とみられています", "とみられている",
    "とみられます", "とみられる",
    "とされています", "とされている",
    "とされます", "とされる",
    "と考えられています", "と考えられている",
    "と考えられます", "と考えられる",
) + tuple(
    noun + suffix
    for noun in _NON_ACTUALISED_NOUNS
    for suffix in ("でした", "だった", "である", "です", "だ")
) + _NON_ACTUALISED_NOUNS + ("べき",)


def _non_actualised_cue(core: str) -> str | None:
    """Clause-final non-actualised modality cue, or None."""
    cue = _final_cue(core, _NON_ACTUALISED_FINAL)
    if cue:
        return cue
    # する計画だ / する方針だ / する意向だ: prospective only
    # with a verb host; the bare nouns (この計画は大きい) are
    # ordinary referents and stay plain.
    match = re.search(
        r"する(計画|方針|意向)"
        r"(?:でした|だった|である|です|だ)?"
        r"(?:が|けど|けれど|し|から|ので|よ|ね)?$", core)
    if match:
        return match.group()
    return None

# Words that merely contain a conditional-looking substring:
# food nouns, はたらく/あたらしい in kana, the たらたら
# adverb, ならず者.  Masked before the conditional scan.
_LEXICAL_MASKS = ("さよなら", "みたらし", "たらこ", "たらい",
                  "ならい事", "かもめ", "はたら", "あたらし",
                  "たらたら", "ならず者")

# Adversative / connective tails a clause-final cue may carry
# inside its span (来るそうだが / 読みたいが / 来ないから), plus
# a polite です glued to the cue (来ないです / らしいです).
_FINAL_TAIL = r"(?:です)?(?:が|けど|けれど|し|から|ので|よ|ね)?$"


def _mask(text: str, words: Iterable[str]) -> str:
    for word in words:
        text = text.replace(word, "〇" * len(word))
    return text


def _final_cue(core: str, cues: Iterable[str]) -> str | None:
    """First cue sitting clause-finally in ``core`` (tail allowed)."""
    for cue in cues:
        if re.search(re.escape(cue) + _FINAL_TAIL, core):
            return cue
    return None


def _phrase_cue(core: str, cues: Iterable[str]) -> str | None:
    for cue in cues:
        if cue in core:
            return cue
    return None


def _speculation_mitai(core: str) -> str | None:
    """Speculation みたい, distinguished from wish 読みたい.

    ``読みたい`` contains the substring ``みたい`` across the
    verb stem (読み) + wish suffix (たい).  Speculation みたい
    instead hosts on a dictionary-form verb / noun / adjective
    and takes a copula (みたいだ/みたいです/みたいだった),
    continues as みたいで, modifies a noun (みたいな人だ), or
    stands bare after a dictionary ending (来るみたい).  A bare
    final みたい after a kanji verb stem (読みたい/飲みたい)
    is the wish suffix, not speculation.
    """
    match = re.search(
        r"みたい(?:だった|です|だ|で)(?:が|けど|けれど|し)?$", core)
    if match:
        # 読みたいです (stem 読み + たいです) also matches
        # みたいです on the surface; the preceding character
        # decides: a dictionary ending / copula / i-adjective
        # host is speculation, a bare verb stem is wish.  A noun
        # host (子供みたいです) is surface-ambiguous with a
        # kanji-stem wish; both are held, so labelling it
        # speculation still blocks a plain assertion.
        before = core[:match.start()]
        if core[match.start():].startswith("みたいです") and before \
                and before[-1] not in "るうくぐすつぬぶむいだ" \
                and re.search(r"[をにへ][^をにへはが]{1,4}$", before):
            return None  # 本を読みたいです: wish, handled there
        return match.group()
    if re.search(r"みたいな[^、。]{1,8}(?:だ|です)$", core):
        return "みたいな"
    match = re.search(r"([るうくぐすつぬぶむいだ])みたい$", core)
    if match:
        return "みたい"
    return None


def _wish_tai(core: str) -> str | None:
    """Clause-final wish たい, excluding speculation みたいだ."""
    cue = _final_cue(core, _WISH_FINAL)
    if cue is None:
        return None
    if cue.startswith("たい") or cue in ("たかった", "たくない",
                                         "たくなった"):
        # みたいだ/みたいです/みたいだった: the たい belongs
        # to speculation みたい + copula, not to a wish suffix
        # (読みたいだ is ungrammatical; 読みたいです is the one
        # surface-ambiguous case, resolved in _speculation_mitai
        # by the object-particle context -- if that returned a
        # speculation cue, do not also claim a wish).
        if _speculation_mitai(core) is not None:
            return None
    return cue


# Past-time anchors for the realised temporal reading of
# たら/だら/と (昨日行ったら店が閉まっていた).  Anchored +
# past consequent + no counterfactual tail is asserted fact;
# unanchored discovery (扉を開けたら猫がいた) stays held,
# because cue grammar cannot separate it from hypothetical.
_PAST_ANCHORS = (
    "一昨日", "昨日", "昨夜", "今朝", "先週", "先月", "去年",
    "昨年", "さっき", "先ほど", "この前", "きのう", "ゆうべ",
    "けさ", "おととい")
_COUNTERFACTUAL_TAILS = (
    "のに", "だろう", "でしょう", "はず", "かもしれない",
    "よかった", "良かった")

# Speech / thought / report verb shapes after quotative と.
# Verb forms only: a consequent noun (押すと発表が始まる,
# 降ると答えが変わる) is still a conditional consequent.
_QUOTATIVE_AFTER_TO = (
    "言", "思", "聞", "話", "書", "決め", "約束", "のこと",
    "の噂", "の話", "の報告", "の報道", "の見方", "の指摘",
    "の声",
    "いい", "き", "時", "ころ", "も", "は", "して", "いう",
    "言う", "発表した", "発表する", "発表し", "述べた",
    "述べる", "述べ", "語った", "語る", "伝えた", "伝える",
    "示した", "示す", "主張した", "主張する", "指摘した",
    "指摘する", "説明した", "説明する", "回答した",
    "回答する", "答えた", "答える", "強調した", "強調する",
    "認めた", "認める", "考えた", "考える", "信じた",
    "信じる", "感じた", "感じる", "叫んだ", "叫ぶ",
    "明かした", "明らかにした", "明らかにする")


def _consequent_starts(rest: str) -> bool:
    """Can ``rest`` begin a conditional consequent?

    Not if it starts with a particle or copula: that shape is
    a noun carrying a cue-looking substring (たらを, 手羽は,
    奈良に).  Empty / 、-initial is a trailing conditional.
    """
    if not rest or rest.startswith("、"):
        return True
    if rest[0] in "をがはとへにもで":
        return False
    if rest.startswith(("です", "だった", "である", "でした",
                        "まで")):
        return False
    if rest in ("だ", "か") or rest.startswith(
            ("だ。", "だよ", "だね", "か。", "か？")):
        return False
    return not (rest.startswith("から")
                and not rest.startswith("からだ"))


def _anchored_temporal(core: str, start: int, end: int) -> bool:
    antecedent = re.split(r"[。！？!?\n]", core[:start])[-1]
    if not any(anchor in antecedent for anchor in _PAST_ANCHORS):
        return False
    consequent = core[end:].lstrip("、")
    if any(tail in consequent for tail in _COUNTERFACTUAL_TAILS):
        return False
    tail = consequent.rstrip("。！？!?").rstrip("よね")
    return len(tail) >= 2 and tail.endswith(("た", "だ"))


def _conditional_cue(core: str) -> str | None:
    """Conditional ば/たら/だら/なら/場合/と, host-aware.

    Host morphology, independently derived: the godan ば-form
    is stem + e-row + ば (行けば/読めば/話せば/買えば), the
    ichidan/suru/kuru and adjective/negative forms end れば
    (見れば/すれば/来れば/高ければ/なければ), and the stem
    kana before れば may itself look like a particle
    (上がれば/とれば/でれば/にれば/はれば/もれば) -- particle
    + れば is ungrammatical, so no particle blacklist on the
    host.  んだら (読んだら) is the む/ぶ/ぬ たら-form.
    たらこ/さよなら/ならった are masked or excluded by the
    consequent shape; quotative と (と言った/と発表した/
    と決めた/読むとき) is not conditional と (読むと眠く
    なる, 高いと買わない, 学生だと割引がある).
    """
    masked = _mask(core, _LEXICAL_MASKS)
    # (position, cue, end, temporal_exemptible)
    found: list[tuple[int, str, int, bool]] = []

    match = re.search(r"場合(?:は|、|には)", masked)
    if match and match.start() > 0:
        found.append((match.start(), "場合",
                      match.start() + 2, False))
    if "としても" in masked:
        at = masked.index("としても")
        found.append((at, "としても", at + 4, False))

    # ば-form: a stem character, an e-row kana, then ば.
    for match in re.finditer(
            r"([えけせてねへめれげぜでべ])ば", masked):
        if match.start() == 0 \
                or masked[match.start() - 1] in "、 \t　「『":
            continue
        if _consequent_starts(masked[match.end():]):
            found.append((match.start(), match.group(),
                          match.end(), False))

    # たら on any past stem (でたら/にたら included).
    for match in re.finditer("たら", masked):
        if match.start() == 0 \
                or masked[match.start() - 1] in "、 \t　「『":
            continue
        if _consequent_starts(masked[match.end():]):
            found.append((match.start(), "たら",
                          match.end(), True))

    # だら only with its ん host (くだらない never matches).
    for match in re.finditer("んだら", masked):
        if _consequent_starts(masked[match.end():]):
            found.append((match.start() + 1, "だら",
                          match.end(), True))

    # ならば / なら on noun, verb, adjective or particle
    # hosts (ももなら/彼となら); 習う in kana (ならう/ならった)
    # is excluded by its う/っ shape.
    for match in re.finditer("ならば", masked):
        if match.start() > 0 \
                and masked[match.start() - 1] not in "、 \t　「『" \
                and _consequent_starts(masked[match.end():]):
            found.append((match.start(), "ならば",
                          match.end(), False))
    for match in re.finditer(r"なら(?![ばうっ])", masked):
        if match.start() == 0 \
                or masked[match.start() - 1] in "、 \t　「『":
            continue
        if _consequent_starts(masked[match.end():]):
            found.append((match.start(), "なら",
                          match.end(), False))

    # Conditional と: dictionary-form / adjective / copula
    # host + と + consequent, quotative shapes excluded.
    for match in re.finditer(
            r"[るうくぐすつぬぶむいだ]と", masked):
        rest = masked[match.end():]
        if not rest:
            continue
        if masked[:match.end()].endswith("によると"):
            continue
        if rest.startswith(_QUOTATIVE_AFTER_TO):
            continue
        found.append((match.end() - 1, "と", match.end(), True))

    found.sort(key=lambda item: (item[0], -len(item[1])))
    for start, cue, end, exemptible in found:
        if exemptible and _anchored_temporal(masked, start, end):
            continue
        return cue
    return None


def _negation(core: str) -> tuple[str | None, str | None]:
    """(clause-final negation, embedded negation) cues.

    Lexical ない (危ない/少ない) is masked; speculation
    しかない/に違いない and double negation are not plain
    negation.  Embedded negation (来ない人を待った) is held
    material, distinct from clause-final negation (来ない).
    ずに (言わずに帰った) is a plain asserted adjunct here,
    not embedded negation.
    """
    # Lexical past forms too: 危なかった/少なかった are the
    # adjective's past, not negation (危くなかった is, and does
    # not contain the lexical past as a substring).
    masked = _mask(core, _LEXICAL_NAI + tuple(
        word[:-2] + "なかった" for word in _LEXICAL_NAI))
    masked = _mask(masked, ("しかありません", "しかない",
                            "に間違いない", "に違いない")
                   + _DOUBLE_NEGATION)
    final = _final_cue(masked, _NEGATION_FINAL)
    embedded = None
    match = re.search(r"(なかった|ない)(?=[^、。！？!?\s])", masked)
    if match and not (final and masked.endswith(
            match.group(1))):
        # A final cue followed only by an adversative tail is
        # clause-final, not embedded (来ないが).
        tail = masked[match.end():]
        if not re.fullmatch(r"(?:が|けど|けれど|し|から|ので|よ|ね)?",
                            tail):
            embedded = match.group(1)
    return final, embedded


# Independent opinion/evaluative predicate check (own lexicon,
# own predicate-zone rule; descriptive 広い/青い excluded,
# subject-phrase evaluation does not count).  Utility /
# recommendation / importance words judge the subject as
# predicates (便利だ / おすすめだ / 重要だ) but stay plain
# inside a subject phrase with a factual main predicate
# (重要な会議は明日開かれる), which the zone rule excludes.
_OPINION_WORDS = (
    "すばらし", "素晴らし", "すご", "凄", "最高", "抜群",
    "優れ", "優秀", "立派", "見事", "幸運", "感動",
    "楽し", "面白", "おもしろ", "嬉し", "うれし",
    "美味し", "おいし", "かわい", "可愛", "美し",
    "綺麗", "きれい", "優し", "ひど", "酷い", "最悪",
    "残念", "つまらない", "悲し", "寂し", "不振",
    "不思議", "ダメ", "駄目", "煩わし", "感極ま",
    "効率的", "便利", "おすすめ", "オススメ", "お薦め",
    "推奨", "重要", "大切", "不可欠", "魅力的",
    "主観", "意見", "感想",
    "見解", "感じます", "感じました", "気がします",
    "気がする", "思います", "思いました",
)
# Ambiguous evaluation nouns count only as predicate head:
# 人気だ / 話題の映画だ / 魅力がある judge the subject,
# while 人気投票の結果は… / 注目度は3倍だ keep the noun in
# the subject phrase (outside the zone) and 話題となった /
# 注目を浴びている report events.  必要になる / べきだ are
# normative predicates.  Degree-marked 使える is a usability
# judgement; bare capability (この券は明日使える) is not.
_OPINION_HEAD_PATTERNS = (
    r"人気(?:である|だった|でした|です|だ|があります|がある"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|度|[0-9０-９])))",
    r"注目(?:である|だった|でした|です|だ|の的|度も高い"
    r"|度が高い)",
    r"話題(?:である|だった|でした|です|だ"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|[0-9０-９])))",
    r"魅力(?:である|だった|でした|です|だ|があります|がある"
    r"|に溢れ|にあふれ|たっぷり|満載)",
    r"期待(?:できそう|できる|である|だった|でした|です|だ"
    r"|の(?!(?:投票|ランキング|順位|結果|調査|度|[0-9０-９])))",
    r"必要(?:である|だった|でした|です|だ|があります|がある"
    r"|になります|になる|になって|となった|となる)",
    r"べき(?:ではありません|ではない|でない|である|だった"
    r"|でした|です|だ)?(?=$|、|が|けど|から|ので|よ|ね)",
    r"(?:ほんとに|本当に|意外と|かなり|とても|すごく|実に"
    r"|よく)使える",
)
_PREDICATE_TAIL = re.compile(
    r"(?:ました|ます|だった|である|です|だ|た|る|う|く|ぐ"
    r"|す|つ|ぬ|ぶ|む|い)$")


def _opinion_cue(core: str) -> str | None:
    # Predicate zone: after the topic は when present; a
    # copula/nominal-final clause is all predicate; otherwise
    # what follows the subject が, so an evaluative subject
    # phrase (優れた選手が優勝した) does not count.  A
    # verb-stem が (仕上がっている) is not a subject particle.
    if "は" in core:
        predicate = core.split("は", 1)[1]
    elif re.search(r"(?:である|だった|でした|です|だ)"
                   r"(?:よ|ね)?$", core) \
            or not _PREDICATE_TAIL.search(core):
        predicate = core
    else:
        predicate = core
        idx = core.find("が")
        while idx > 0:
            after = core[idx + 1:]
            if not after.startswith(
                    ("って", "ている", "ってる", "った")):
                predicate = after
                break
            idx = core.find("が", idx + 1)
    for word in _OPINION_WORDS:
        if word in ("意見", "感想", "見解"):
            # Stance noun as predicate head only; 意見を聞いた
            # is a factual event about an opinion.
            if re.search(
                    word + r"(?:である|だった|でした|です|だ"
                    r"|よ|ね)?$", predicate):
                return word
        elif word == "最高":
            # 気温は最高35度だ is measured, 最高だ is praise.
            if re.search(r"最高(?![0-9０-９])", predicate):
                return word
        elif word in predicate:
            return word
    for pattern in _OPINION_HEAD_PATTERNS:
        match = re.search(pattern, predicate)
        if match:
            return match.group()
    return None


def _categories(span_text: str) -> dict[str, str]:
    """Held-cue categories present in a span: category -> cue.

    Categories: fiction, quote, hearsay, speculation, wish,
    conditional, negation (clause-final), embedded_negation,
    double_negation, question, figurative, imperative,
    non_actualised_modality, metaphor_suspect.
    """
    found: dict[str, str] = {}
    raw = span_text.strip(" \t　")
    question_mark = raw.endswith(("？", "?"))
    core = raw.rstrip("。！？!?").strip(" \t　")
    if not core:
        return found
    masked = _mask(core, _LEXICAL_MASKS)

    for marker in _FICTION_MARKERS:
        if re.search(r"(?:^|、)" + re.escape(marker), core):
            found["fiction"] = marker
            break
    if re.search(r"[「『][^」』]*[」』]\s*(?:と|って)"
                 r"[^、。]{0,12}?(?:言|話|聞|述|叫|答)", core):
        found["quote"] = "「」+と言った"
    cue = _phrase_cue(core, _HEARSAY_PHRASES) \
        or _final_cue(masked, _HEARSAY_FINAL)
    if cue:
        found["hearsay"] = cue
    cue = _phrase_cue(core, _SPECULATION_PHRASES) \
        or _final_cue(masked, _SPECULATION_FINAL) \
        or _speculation_mitai(core)
    if cue:
        found["speculation"] = cue
    cue = _phrase_cue(core, _WISH_PHRASES) or _wish_tai(core)
    if cue:
        found["wish"] = cue
    cue = _conditional_cue(core)
    if cue:
        found["conditional"] = cue
    cue = _phrase_cue(core, _DOUBLE_NEGATION)
    if cue:
        found["double_negation"] = cue
    final_neg, embedded_neg = _negation(core)
    if final_neg:
        found["negation"] = final_neg
    if embedded_neg:
        found["embedded_negation"] = embedded_neg
    if question_mark or re.search(
            r"(?:かしら|かな|かね|ですか|ますか|か)$", core) \
            or re.match(r"(?:誰が|何が|誰を|何を)", core):
        # Final か only: 何か起きた / どこかへ行った keep か
        # mid-clause and stay plain; 誰も来なかった is negated.
        if not re.search(r"かも(?:ね|よ|な)?$", core):
            found["question"] = "か"
    cue = _phrase_cue(core, _FIGURATIVE)
    if cue:
        found["figurative"] = cue
    cue = _metaphor_suspect(core)
    if cue:
        found["metaphor_suspect"] = cue
    cue = _final_cue(core, _IMPERATIVE_FINAL)
    if cue:
        found["imperative"] = cue
    cue = _non_actualised_cue(core)
    if cue:
        found["non_actualised_modality"] = cue
    cue = _opinion_cue(core)
    if cue:
        found["opinion"] = cue
    return found


# Cues glued directly to a span's end in the raw text: the span
# was trimmed just before its held cue.
_SUFFIX_CUES = (
    "なければならない", "なくてはならない", "てはいけない",
    "ことになっている", "必要がある", "ほうがいい",
    "とみられている", "とみられる", "とされている",
    "とされる", "と考えられる",
    "べきではありません", "べきではない",
    "べきでした", "べきです", "べきだった", "べきだ",
    "予定でした", "予定です", "予定だった", "予定だ",
    "つもりでした", "つもりです", "つもりだった", "つもりだ",
    "見込みです", "見込みだ", "見通しです", "見通しだ",
    "予想です", "予想だ", "予報です", "予報だ",
    "と言われている", "と言っていた", "と言った", "とのことだ",
    "とのこと", "かもしれない", "かもしれません",
    "みたいだった", "みたいです", "みたいだ", "ようです",
    "ようだ", "そうです", "そうだ", "らしい", "だろう",
    "でしょう", "っぽい", "といいな", "てほしい", "ほしい",
    "ではない", "じゃなかった", "くなかった", "なかった",
    "じゃない", "くない", "ない", "たら", "だら", "ならば",
    "なら", "えば", "けば", "せば", "てば", "ねば", "へば",
    "めば", "れば", "げば", "ぜば", "でば", "べば",
    "と発表した", "と発表する", "と述べた", "と主張した",
    "と説明した",
    "たい", "かも", "って", "かな", "かね", "かしら", "か",
)


def _context_held(text: str, start: int, end: int) -> list[str]:
    """Held framing immediately outside a span, same sentence.

    Only framing that scopes over the span counts: a fiction /
    hearsay-source / conditional prefix clause or an unmatched
    quote opening before it, and a held cue or speech
    attribution glued to its end after it.  A neighbouring
    clause separated by 、 (雨が降ったが、明日は晴れてほしい)
    does not scope over this span and is ignored.
    """
    reasons: list[str] = []
    prefix = re.split(r"[。！？!?\n]", text[:start])[-1]
    suffix = re.split(r"[。！？!?\n]", text[end:], maxsplit=1)[0]
    stripped_prefix = prefix.strip(" \t　")
    if stripped_prefix:
        if stripped_prefix.count("「") > stripped_prefix.count("」") \
                or stripped_prefix.count("『") \
                > stripped_prefix.count("』"):
            reasons.append("span sits inside an open quote")
        head = stripped_prefix.rstrip("、")
        for marker in _FICTION_MARKERS:
            if head.endswith(marker):
                reasons.append(
                    f"fiction framing {marker!r} immediately "
                    f"before span")
                break
        if head.endswith("によると"):
            reasons.append("hearsay source によると immediately "
                           "before span")
        # Conditional prefix clause in any host form (上がれば、
        # 行けば、読んだら、学生なら、降ると).  Two shapes do
        # not scope as conditions: quotative と before a report
        # verb inside the span (彼は来ると|発表した), and the
        # anchored temporal reading (昨日行ったら、店が閉まって
        # いた) with a past, non-counterfactual span.
        if re.search(r"(?:たら|だら|ならば|なら|"
                     r"[えけせてねへめれげぜでべ]ば|"
                     r"[るうくぐすつぬぶむいだ]と)、?$", head) \
                and "、" in stripped_prefix:
            span_text = text[start:end]
            quotative = head.endswith("と") and span_text \
                .startswith(_QUOTATIVE_AFTER_TO)
            temporal = any(anchor in head
                           for anchor in _PAST_ANCHORS) \
                and re.search(r"(?:たら|だら|と)、?$", head) \
                and not any(tail in span_text + suffix
                            for tail in _COUNTERFACTUAL_TAILS) \
                and span_text.rstrip("。！？!?よね") \
                .endswith(("た", "だ"))
            if not quotative and not temporal:
                reasons.append("conditional clause immediately "
                               "before span")
    if suffix and not suffix.startswith(("、", " ", "　")):
        if re.match(r"[」』]\s*(?:と|って)"
                    r"[^、。]{0,12}?(?:言|話|聞|述|叫|答)",
                    suffix):
            reasons.append("quote + speech attribution "
                           "immediately after span")
        else:
            for cue in _SUFFIX_CUES:
                if suffix.startswith(cue):
                    reasons.append(
                        f"held cue {cue!r} glued to span end "
                        f"in raw text (trimmed span?)")
                    break
    return reasons


# ---------------------------------------------------------------------------
# The checker
# ---------------------------------------------------------------------------

def _as_tuple(value: Any) -> tuple[Any, ...] | None:
    return tuple(value) if isinstance(value, (tuple, list)) else None


def _span_bearing(result: Any) -> list[Any]:
    items: list[Any] = []
    seen: set[int] = set()
    for name in ("claims", "unresolved_references", "ambiguous",
                 "unknowns"):
        for item in _as_tuple(getattr(result, name, ())) or ():
            if id(item) not in seen:
                seen.add(id(item))
                items.append(item)
    return items


def validate_independent(text: Any, language_result: Any) \
        -> IndependentReport:
    """Independently re-check a language result against raw text.

    Separate implementation from the language/structure layers
    (see module docstring for the import boundary).  Malformed
    input that cannot be checked at all is UNVERIFIED, never
    PASS; a recognised held cue scoping over a plain claim is
    FAIL.  Never raises.
    """
    if not isinstance(text, str) or language_result is None:
        return _report([IndependentCheck(
            "independent_input", UNVERIFIED,
            "text is not a string or result is missing; "
            "independent check could not be run")])
    claims = _as_tuple(getattr(language_result, "claims", None))
    if claims is None:
        return _report([IndependentCheck(
            "independent_input", UNVERIFIED,
            "result.claims is not a tuple/list; independent "
            "check could not be run")])

    checks: list[IndependentCheck] = []

    # Result-level contracts from the spec.
    contract_reasons: list[str] = []
    if getattr(language_result, "source_text", None) != text:
        contract_reasons.append("result.source_text != supplied text")
    language_id = getattr(language_result, "language_id", None)
    if language_id is not None and language_id != _EXPECTED_LANGUAGE_ID:
        contract_reasons.append(
            f"language_id {language_id!r} != "
            f"{_EXPECTED_LANGUAGE_ID!r}")
    if getattr(language_result, "causal_claim", False):
        contract_reasons.append("causal_claim is True")
    if getattr(language_result, "hypothesis_accepted", False):
        contract_reasons.append("hypothesis_accepted is True")
    if _as_tuple(getattr(language_result, "discovered_rules", ())):
        contract_reasons.append("discovered_rules is not empty")
    checks.append(IndependentCheck(
        "independent_contracts",
        FAIL if contract_reasons else PASS,
        "; ".join(contract_reasons) or
        "source_text/language_id/causal/hypothesis contracts hold"))

    if claims:
        checks.append(IndependentCheck(
            "independent_claim_presence", PASS,
            f"{len(claims)} claim(s) present"))
    else:
        checks.append(IndependentCheck(
            "independent_claim_presence", HOLD,
            "no claims: claimless text is held, never admitted "
            "as settled evidence"))

    items = _span_bearing(language_result)

    # Span integrity + field substrings, from the raw text.
    span_bad: list[str] = []
    span_reasons: list[str] = []
    for item in items:
        evidence_id = getattr(item, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        span = getattr(item, "span", None)
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        span_text = getattr(span, "text", None)
        if not _is_int(start) or not _is_int(end) \
                or not isinstance(span_text, str):
            span_bad.append(evidence_id)
            span_reasons.append(
                f"{evidence_id}: malformed span "
                f"start={start!r} end={end!r}")
            continue
        if not (0 <= start <= end <= len(text)):
            span_bad.append(evidence_id)
            span_reasons.append(
                f"{evidence_id}: span {start}:{end} out of range "
                f"for source length {len(text)}")
            continue
        if text[start:end] != span_text:
            span_bad.append(evidence_id)
            span_reasons.append(
                f"{evidence_id}: span text {span_text!r} != "
                f"raw source[{start}:{end}] {text[start:end]!r}")
            continue
        for field_name in ("subject", "predicate", "object",
                           "condition", "consequent", "source_hint"):
            value = getattr(item, field_name, None)
            if value is None:
                continue
            if not isinstance(value, str) or not value \
                    or value not in span_text:
                span_bad.append(evidence_id)
                span_reasons.append(
                    f"{evidence_id}: {field_name} {value!r} is not "
                    f"a non-empty substring of its span")
        for field_name in ("cues", "time_words"):
            values = getattr(item, field_name, None)
            if values is None:
                continue
            if not isinstance(values, tuple) or not all(
                    isinstance(v, str) for v in values):
                span_bad.append(evidence_id)
                span_reasons.append(
                    f"{evidence_id}: {field_name} is not a tuple "
                    f"of strings")
                continue
            for value in values:
                if value not in span_text:
                    span_bad.append(evidence_id)
                    span_reasons.append(
                        f"{evidence_id}: {field_name} entry "
                        f"{value!r} not in span")
    checks.append(IndependentCheck(
        "independent_span_fields",
        FAIL if span_bad else PASS,
        "; ".join(span_reasons) or
        "every span is an exact raw substring and every "
        "subject/predicate/object field occurs inside its span",
        tuple(span_bad)))

    # Evidence ids from the spec formula.
    evidence_bad: list[str] = []
    evidence_reasons: list[str] = []
    evidence_unverified = False
    for item in items:
        span = getattr(item, "span", None)
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        evidence_id = getattr(item, "evidence_id", None)
        if not _is_int(start) or not _is_int(end) \
                or not isinstance(evidence_id, str):
            evidence_unverified = True
            continue
        expected = _evidence_id(text, start, end)
        if evidence_id != expected:
            evidence_bad.append(evidence_id)
            evidence_reasons.append(
                f"evidence_id {evidence_id} != independently "
                f"recomputed {expected}")
    if evidence_bad:
        checks.append(IndependentCheck(
            "independent_evidence_id", FAIL,
            "; ".join(evidence_reasons), tuple(evidence_bad)))
    elif evidence_unverified:
        checks.append(IndependentCheck(
            "independent_evidence_id", UNVERIFIED,
            "some span/evidence_id malformed; id recomputation "
            "could not be run for every item"))
    else:
        checks.append(IndependentCheck(
            "independent_evidence_id", PASS,
            "every evidence_id recomputes from the spec formula"))

    # Kind / modality / polarity / type consistency (own table).
    kind_bad: list[str] = []
    kind_reasons: list[str] = []
    for claim in claims:
        kind = getattr(claim, "kind", None)
        evidence_id = getattr(claim, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        if kind not in _KIND_TABLE:
            kind_bad.append(evidence_id)
            kind_reasons.append(
                f"{evidence_id}: kind {kind!r} is not a known "
                f"claim kind")
            continue
        claim_type, modality, polarities = _KIND_TABLE[kind]
        if type(claim) is not claim_type:
            kind_bad.append(evidence_id)
            kind_reasons.append(
                f"{evidence_id}: kind {kind!r} on "
                f"{type(claim).__name__}, must be "
                f"{claim_type.__name__}")
        if getattr(claim, "modality", None) != modality:
            kind_bad.append(evidence_id)
            kind_reasons.append(
                f"{evidence_id}: kind {kind} with modality "
                f"{getattr(claim, 'modality', None)!r}, must be "
                f"{modality!r}")
        polarity = getattr(claim, "polarity", None)
        if not _is_int(polarity) or polarity not in polarities:
            kind_bad.append(evidence_id)
            kind_reasons.append(
                f"{evidence_id}: kind {kind} with polarity "
                f"{polarity!r}")
    checks.append(IndependentCheck(
        "independent_kind_modality",
        FAIL if kind_bad else (PASS if claims else NA),
        "; ".join(kind_reasons) or
        ("kind/type/modality/polarity consistent"
         if claims else "no claims to check"),
        tuple(kind_bad)))

    # Held-cue discipline: the common-cause check.
    held_bad: list[str] = []
    held_reasons: list[str] = []
    held_unverified: list[str] = []
    for claim in claims:
        kind = getattr(claim, "kind", None)
        evidence_id = getattr(claim, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        span = getattr(claim, "span", None)
        span_text = getattr(span, "text", None)
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        if not isinstance(span_text, str) or kind not in _KIND_TABLE:
            held_unverified.append(evidence_id)
            continue
        categories = _categories(span_text)
        if kind in ("asserted", "negated"):
            for category, cue in sorted(categories.items()):
                if kind == "negated" and category in (
                        "negation", "embedded_negation"):
                    continue
                held_bad.append(evidence_id)
                held_reasons.append(
                    f"{evidence_id}: {category} cue {cue!r} in "
                    f"span but claim kind is {kind}")
            if kind == "negated" and "negation" not in categories:
                held_bad.append(evidence_id)
                held_reasons.append(
                    f"{evidence_id}: negated claim without "
                    f"clause-final negation in its span")
            if _is_int(start) and _is_int(end) \
                    and 0 <= start <= end <= len(text):
                for reason in _context_held(text, start, end):
                    held_bad.append(evidence_id)
                    held_reasons.append(f"{evidence_id}: {reason} "
                                        f"but claim kind is {kind}")
        elif kind == "reported":
            if "hearsay" not in categories \
                    and "quote" not in categories:
                held_bad.append(evidence_id)
                held_reasons.append(
                    f"{evidence_id}: reported claim without a "
                    f"hearsay/quote cue in its span")
        elif kind == "conditional":
            if "conditional" not in categories:
                held_bad.append(evidence_id)
                held_reasons.append(
                    f"{evidence_id}: conditional claim without "
                    f"a conditional cue in its span")
            for category in ("wish", "hearsay", "quote"):
                if category in categories:
                    held_bad.append(evidence_id)
                    held_reasons.append(
                        f"{evidence_id}: {category} cue "
                        f"{categories[category]!r} in span but "
                        f"claim kind is conditional (held "
                        f"uncertain/reported in the spec)")
        elif kind == "uncertain":
            if not categories:
                held_unverified.append(evidence_id)
                held_reasons.append(
                    f"{evidence_id}: uncertain claim with no "
                    f"held cue this checker recognises; its "
                    f"held status could not be verified")
        # unknown: held material, handled below; no cue demand.
    if held_bad:
        checks.append(IndependentCheck(
            "independent_held_cues", FAIL,
            "; ".join(held_reasons), tuple(held_bad)))
    elif held_unverified:
        checks.append(IndependentCheck(
            "independent_held_cues", UNVERIFIED,
            "; ".join(held_reasons) or
            "held-cue discipline could not be verified for "
            "every claim", tuple(held_unverified)))
    else:
        checks.append(IndependentCheck(
            "independent_held_cues",
            PASS if claims else NA,
            "no recognised held cue scopes over a plain claim; "
            "reported/conditional claims carry their cues"
            if claims else "no claims to check"))

    # Held material blocks admission as settled evidence.
    held_ids: list[str] = []
    for claim in claims:
        if getattr(claim, "kind", None) == "unknown" \
                and isinstance(getattr(claim, "evidence_id", None),
                               str):
            held_ids.append(claim.evidence_id)
    for name in ("ambiguous", "unresolved_references", "unknowns"):
        for item in _as_tuple(getattr(language_result, name, ())) \
                or ():
            evidence_id = getattr(item, "evidence_id", None)
            if isinstance(evidence_id, str) \
                    and evidence_id not in held_ids:
                held_ids.append(evidence_id)
    if held_ids:
        checks.append(IndependentCheck(
            "independent_held_items", HOLD,
            "unknown/ambiguous/unresolved material blocks "
            "admission as settled evidence", tuple(held_ids)))
    else:
        checks.append(IndependentCheck(
            "independent_held_items", PASS,
            "no unknown/ambiguous/unresolved material"))

    return _report(checks)

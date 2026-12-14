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
MODALITY_CUES = ("かもしれない", "かもしれません", "だろう", "でしょう",
                 "はずだ", "はずです", "と思う", "と思われる",
                 "って思う", "って思った", "可能性がある",
                 "みたいだ", "みたいです", "みたい",
                 "ようだ", "ようです", "っぽい", "かも",
                 "恐れがある", "恐れがあります", "おそれがある",
                 "に違いない", "に間違いない",
                 "しかない", "しかありません")
WISH_CUES = ("てほしい", "て欲しい", "ほしい", "欲しい")
CONDITION_CUES = ("場合", "たら", "れば", "なら")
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
    """Split a sentence span on 、 into clause spans."""
    out: list[tuple[int, int]] = []
    pos = start
    for i in range(start, end):
        if source[i] == "、":
            s, e = _trim(source, pos, i)
            if s < e:
                out.append((s, e))
            pos = i + 1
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


_CONDITION_AFTER_PARTICLES = "をがはとへにもで"


def condition_cue_in(text: str) -> Optional[tuple[str, int]]:
    """Earliest valid (condition cue, index), or ``None``.

    たら/れば/なら are conditions only after a predicate stem
    and before a consequent: たらこ (preceded by は, a noun)
    and さよならを (followed by を, an object) do not trigger.
    """
    best: Optional[tuple[str, int]] = None
    for cue in CONDITION_CUES:
        idx = text.find(cue)
        while idx >= 0:
            before = text[idx - 1] if idx > 0 else ""
            after = text[idx + len(cue):]
            valid = idx > 0 and before not in "はがをにへとでも、"
            if cue == "場合":
                valid = valid and (not after
                                   or after[0] in "、はに")
            elif after and after[0] in _CONDITION_AFTER_PARTICLES:
                valid = False
            if valid:
                if best is None or idx < best[1]:
                    best = (cue, idx)
                break
            idx = text.find(cue, idx + 1)
    return best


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

def _split_subject(text: str) -> tuple[Optional[str], str]:
    """Shortest は/が split: earliest topic/subject particle wins.

    Returns (subject, rest); subject is None when no particle
    split exists (omitted subject -- never invented).
    """
    best: Optional[int] = None
    for particle in ("は", "が"):
        idx = text.find(particle)
        while idx == 0:  # particle cannot start the subject
            idx = text.find(particle, idx + 1)
        if idx > 0 and (best is None or idx < best):
            best = idx
    if best is None or best > 24:
        return None, text
    subject = text[:best]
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
            return subject, ending, rest[:-len(ending)]
    obj, predicate = _split_object(rest)
    return subject, (predicate or None), obj


def _is_fragment(text: str) -> bool:
    if len(text) <= 2:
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

    def _base(self, start: int, end: int, text: str) -> dict:
        subject, predicate, obj = _structural(text)
        if subject in PRONOUNS:
            subject = None  # unresolved reference, not a subject
        elif subject and subject not in self.explicit_subjects:
            self.explicit_subjects.append(subject)
        return {
            "span": _span(self.source, start, end),
            "evidence_id": self._evidence(start, end),
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "time_words": _time_words(text),
        }

    def classify(self, start: int, end: int,
                 is_question: bool = False) -> Claim:
        """Classify one clause span into exactly one claim."""
        text = self.source[start:end]
        base = self._base(start, end, text)
        self._register_references(start, end)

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

        # Wishes are held, not asserted.  たい excludes みたい.
        wishes = _find_cues(text, WISH_CUES)
        if re.search(r"(?<!み)たい(?:です|。|$|と|な)", text) or \
                text.endswith("たい"):
            wishes.append("たい")
        if wishes:
            return held(UncertainClaim, cues=tuple(wishes),
                        reason="wish", polarity=held_polarity)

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
        for clause_start, clause_end in clauses:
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
            claim = self.classify(clause_start, clause_end, is_question)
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

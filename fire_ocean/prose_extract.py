"""Prose relation extraction beyond definitional templates.

The frozen extractor (``web_cycle.extract_triples``, unchanged
under the evaluation freeze) recognizes a handful of definitional
sentence forms only, which is why real-web prose yielded almost
no triples and surviving real-web triples were all Wikidata.
This module is a *separate, additive* extractor for ordinary
prose; it does not replace the frozen one in the adjudication
path, and no fixture number here changes frozen results.

What it adds, pattern-based only (no external LLM, no language
understanding claimed):

- Japanese: classification (に分類される / に属する), copula
  definitions (である / です / とは〜である), location
  (に位置する / にある / に生息する), part/whole (の一部である /
  に含まれる / から構成される / を含む), causation
  (を引き起こす / の原因となる / により〜が発生), use
  (に用いられる / 利用される / 使われる), origin
  (によって書かれた / 開発された), relatedness, possession,
  appositive definitions (哺乳類であるクジラは…), clause
  chaining with 、 and omitted subjects carried from the topic
  or the previous explicit subject.
- English: copula (is a/an/the), classified as, located in,
  part of, consists of, contains, causes, used for/to, belongs
  to, related to, passive origin (was discovered/built/written
  by), pronoun subjects resolved to the previous explicit
  subject (They live in …).
- Negation and hedging are detected and reported, not silently
  asserted: negated claims get ``polarity=-1``, hedged claims
  (可能性がある / とされる / may / might …) get
  ``modality="hedged"``.  ``extract_prose`` returns only
  asserted positive triples, so negated/hedged prose does not
  pollute the graph as fact.
- Precision guards: pronoun subjects are dropped (unless
  resolvable to a previous subject), na-adjective copula
  predicates (静かである) are not extracted as ``is_a``,
  questions are skipped, demonstrative prefixes are stripped.

Honest limits: still surface patterns.  Word order variants,
long-distance dependencies, metaphor, naming constructions
and many real prose constructions are missed; objects often
carry modifiers (strict precision well below lenient).
Precision/recall are measured on the prose fixture
(``prose_fixture.py``, same-author sanity check) and on a
small hand-judged real-prose corpus (``real_prose.py``);
neither certifies real-web precision at scale.  Each claim
carries a heuristic ``confidence`` ranking score; callers can
gate low-confidence triples out of adjudication.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .graph import Triple

# ---------------------------------------------------------------------------
# Claim type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProseClaim:
    triple: Triple
    polarity: int = 1            # +1 asserted, -1 negated
    modality: str = "asserted"   # "asserted" | "hedged"
    pattern: str = ""
    sentence: str = ""
    confidence: float = 0.8

    @property
    def is_asserted_fact(self) -> bool:
        return self.polarity > 0 and self.modality == "asserted"


# ---------------------------------------------------------------------------
# Cleaning / guards
# ---------------------------------------------------------------------------

_JA_PRONOUNS = frozenset({
    "彼", "彼女", "それ", "これ", "あれ", "私", "あなた", "彼ら",
    "彼女ら", "自分", "誰", "何", "これら", "それら", "あれら",
})
_EN_PRONOUNS = frozenset({
    "he", "she", "it", "they", "we", "you", "i", "this", "that",
})
# Common na-adjective stems: Xは静かである is a property, not is_a.
_NA_ADJECTIVES = frozenset({
    "静か", "有名", "便利", "大切", "安全", "危険", "重要", "必要",
    "可能", "不可能", "簡単", "複雑", "自由", "元気", "健康", "便利",
    "綺麗", "きれい", "立派", "丈夫", "正確", "適切", "有効", "無効",
    "熱心", "真剣", "親切", "丁寧", "有名", "豊か", "明らか", "確か",
})
_JA_DEMONSTRATIVE = re.compile(r"^(?:この|その|あの|どの)")
_PARENTHETICAL = re.compile(r"[（(][^）)]*[）)]")
_LEADING_CONNECTIVE = re.compile(
    r"^(?:また|そして|一方|しかし|なお|さらに|つまり)[、,]?\s*")


def _clean_ja(term: str) -> str:
    term = _PARENTHETICAL.sub("", term)
    term = _LEADING_CONNECTIVE.sub("", term.strip())
    term = _JA_DEMONSTRATIVE.sub("", term.strip())
    term = re.sub(r"^(?:現在|近年|当時)[、,]", "", term)
    return term.strip(" 「」『』\"'、,。")


def _clean_en(term: str) -> str:
    term = term.strip(" \"'.,;:")
    term = re.sub(r"^(?:a|an|the|this|that|these|those)\s+", "",
                  term, flags=re.IGNORECASE)
    return term.strip()


def _valid(subject: str, obj: str) -> bool:
    if not subject or not obj or subject == obj:
        return False
    if len(subject) > 40 or len(obj) > 32:
        return False
    if subject in _JA_PRONOUNS or subject.lower() in _EN_PRONOUNS:
        return False
    # Fragment guards (observed on real prose): adverbial or
    # bracket/colon fragments are not subjects; disjunctive
    # objects are ambiguous extractions, not facts.
    if subject.endswith(("に", "を", "が", "の", "は", "へ", "と")):
        return False
    if any(ch in subject for ch in "：:）)（("):
        return False
    if "または" in obj or obj.endswith("いずれか"):
        return False
    if subject in ("場所", "こと", "もの", "ため", "現在"):
        return False
    if any(v in obj for v in ("にあり", "にあって", "しており",
                              "されている", "となっている")):
        return False
    return True


# ---------------------------------------------------------------------------
# Negation / hedging normalization (detect, then match the positive form)
# ---------------------------------------------------------------------------

_JA_HEDGES = (
    "可能性がある", "可能性もある", "かもしれない", "かも知れない",
    "とされることが多い", "とされている", "とされる",
    "と考えられている", "と考えられる", "ようである", "らしい",
    "考えられています", "考えられている", "として知られている",
    "として広く知られている", "ことで知られる", "とみられる",
    "と見られる", "可能性がある", "おそれがある",
)
_EN_HEDGE_RE = re.compile(
    r"\b(?:may|might|could)\s+(?=[a-z]+)", re.IGNORECASE)
_EN_HEDGE_PHRASES = ("is thought to be", "is believed to be",
                     "are thought to be", "are believed to be")


def _normalize(sentence: str) -> tuple[str, int, str]:
    """Return (positive-form sentence, polarity, modality)."""
    polarity = 1
    modality = "asserted"
    s = sentence
    for hedge in _JA_HEDGES:
        if hedge in s:
            modality = "hedged"
            s = s.replace(hedge, "")
            # 引き起こす可能性がある -> 引き起こす (already), but
            # 一種とされることが多い -> 一種 ; restore copula below.
            if s.endswith("の一種"):
                s += "である"
            break
    for phrase in _EN_HEDGE_PHRASES:
        if phrase in s.lower():
            modality = "hedged"
            s = re.sub(re.escape(phrase), "is", s, flags=re.IGNORECASE)
            break
    if _EN_HEDGE_RE.search(s):
        modality = "hedged"
        s = _EN_HEDGE_RE.sub("", s)
    # Japanese negation -> positive form.
    ja_neg = (
        ("ではない", "である"), ("でない", "である"),
        ("に分類されない", "に分類される"),
        ("に属さない", "に属する"),
        ("を引き起こさない", "を引き起こす"),
        ("に位置しない", "に位置する"),
        ("に含まれない", "に含まれる"),
        ("は含まれない", "は含まれる"),
        ("含まれていない", "含まれている"),
        ("ではないか", "である"),
    )
    for neg, pos in ja_neg:
        if neg in s:
            polarity = -1
            s = s.replace(neg, pos)
            break
    # English negation -> positive form.
    en_neg = (
        (r"\bis not\b", "is"), (r"\bare not\b", "are"),
        (r"\bdoes not cause\b", "causes"),
        (r"\bdo not cause\b", "cause"),
        (r"\bisn't\b", "is"), (r"\baren't\b", "are"),
    )
    for neg, pos in en_neg:
        if re.search(neg, s, flags=re.IGNORECASE):
            polarity = -1
            s = re.sub(neg, pos, s, flags=re.IGNORECASE)
            break
    return s.strip(), polarity, modality


# ---------------------------------------------------------------------------
# Patterns.  Each: (regex, relation, subject_group, object_group, name)
# subject_group 0 means omitted subject (topic / previous subject).
# ---------------------------------------------------------------------------

_COPULA = r"(?:である|であり|です)"
_JA_PATTERNS: tuple[tuple[re.Pattern, str, int, int, str], ...] = (
    # appositive handled separately (two claims)
    (re.compile(r"^(.+?)とは[、,]?\s*(.+?)" + _COPULA + r"$"),
     "is_a", 1, 2, "ja_towa"),
    (re.compile(r"^(.+?)は(.+?)の一種" + _COPULA + r"$"),
     "is_a", 1, 2, "ja_kind_of"),
    (re.compile(r"^(.+?)は(.+?)に分類され(?:る|た)?$"),
     "is_a", 1, 2, "ja_classified"),
    (re.compile(r"^(.+?)は(.+?)に属する$"),
     "belongs_to", 1, 2, "ja_belongs"),
    (re.compile(r"^(.+?)は(.+?)の一部" + _COPULA + r"$"),
     "part_of", 1, 2, "ja_part_of"),
    (re.compile(r"^(.+?)は(.+?)に含まれる$"),
     "part_of", 1, 2, "ja_included_in"),
    (re.compile(r"^(.+?)は(.+?)から構成される$"),
     "composed_of", 1, 2, "ja_composed_of"),
    (re.compile(r"^(.+?)は(.+?)を含む$"),
     "has_part", 1, 2, "ja_contains"),
    (re.compile(r"^(.+?)は(.+?)に(?:位置する|存在する|生息する|ある)$"),
     "located_in", 1, 2, "ja_located"),
    (re.compile(r"^(.+?)は(.+?)を引き起こす$"),
     "causes", 1, 2, "ja_causes"),
    (re.compile(r"^(.+?)は(.+?)をもたらす$"),
     "causes", 1, 2, "ja_causes2"),
    (re.compile(r"^(.+?)は(.+?)の原因となる$"),
     "causes", 1, 2, "ja_cause_of"),
    (re.compile(r"^(.+?)により(.+?)が発生(?:した|する)?$"),
     "causes", 1, 2, "ja_due_to"),
    (re.compile(r"^(.+?)は(.+?)に(?:使われる|用いられる|利用される|使用される)$"),
     "used_for", 1, 2, "ja_used_for"),
    (re.compile(r"^(.+?)は(.+?)によって(?:書かれた|開発された|作られた|"
                r"発明された|発見された|設立された)$"),
     "created_by", 1, 2, "ja_created_by"),
    (re.compile(r"^(.+?)は(.+?)と(?:関連する|関係する|関係がある)$"),
     "related_to", 1, 2, "ja_related"),
    (re.compile(r"^(.+?)は(.+?)を持つ$"),
     "has", 1, 2, "ja_has"),
    (re.compile(r"^(.+?)は(.+?)に(?:跨る|またがる)$"),
     "located_in", 1, 2, "ja_spans"),
    (re.compile(r"^(.+?)は(.+?)に面している$"),
     "located_in", 1, 2, "ja_faces"),
    (re.compile(r"^(.+?)は(.+?)で構成され(?:る|た)?$"),
     "composed_of", 1, 2, "ja_composed_de"),
    (re.compile(r"^(.+?)は(.+?)に覆われている$"),
     "covered_by", 1, 2, "ja_covered_by"),
    # generic copula last: XはYである
    (re.compile(r"^(.+?)は(.+?)" + _COPULA + r"$"),
     "is_a", 1, 2, "ja_copula"),
    # omitted-subject predicates (subject from topic / previous)
    (re.compile(r"^(.+?)に分類され(?:る|た)?$"),
     "is_a", 0, 1, "ja_omitted_classified"),
    (re.compile(r"^(.+?)の一種" + _COPULA + r"$"),
     "is_a", 0, 1, "ja_omitted_kind"),
    (re.compile(r"^(.+?)に(?:位置する|存在する|生息する|ある)$"),
     "located_in", 0, 1, "ja_omitted_located"),
    (re.compile(r"^(.+?)に属する$"),
     "belongs_to", 0, 1, "ja_omitted_belongs"),
    (re.compile(r"^(.+?)に(?:跨る|またがる)$"),
     "located_in", 0, 1, "ja_omitted_spans"),
    (re.compile(r"^(.+?)で構成され(?:る|た)?$"),
     "composed_of", 0, 1, "ja_omitted_composed_de"),
    # omitted-subject copula: (富士山は、)日本の活火山である
    (re.compile(r"^(.+?)" + _COPULA + r"$"),
     "is_a", 0, 1, "ja_omitted_copula"),
)

_EN_PATTERNS: tuple[tuple[re.Pattern, str, int, int, str], ...] = (
    (re.compile(r"^(.+?) is classified as (?:a |an |the )?(.+)$",
                re.IGNORECASE), "is_a", 1, 2, "en_classified"),
    (re.compile(r"^(.+?) (?:is|are) (?:a )?(?:kind|type) of (.+)$",
                re.IGNORECASE), "is_a", 1, 2, "en_kind_of"),
    (re.compile(r"^(.+?) (?:is|are) located (?:in|on) (.+)$",
                re.IGNORECASE), "located_in", 1, 2, "en_located"),
    (re.compile(r"^(.+?) (?:is|are) located about [\d,.]+ ?"
                r"(?:km|kilometers?|miles?|m) (.+)$", re.IGNORECASE),
     "located_in", 1, 2, "en_located_about"),
    (re.compile(r"^(.+?) (?:is|are) part of (.+)$", re.IGNORECASE),
     "part_of", 1, 2, "en_part_of"),
    (re.compile(r"^(.+?) consists of (.+)$", re.IGNORECASE),
     "composed_of", 1, 2, "en_consists"),
    (re.compile(r"^(.+?) contains (.+)$", re.IGNORECASE),
     "has_part", 1, 2, "en_contains"),
    (re.compile(r"^(.+?) (?:causes|cause) (.+)$", re.IGNORECASE),
     "causes", 1, 2, "en_causes"),
    (re.compile(r"^(.+?) leads to (.+)$", re.IGNORECASE),
     "causes", 1, 2, "en_leads_to"),
    (re.compile(r"^(.+?) (?:is|are) used (?:for|to) (.+)$",
                re.IGNORECASE), "used_for", 1, 2, "en_used_for"),
    (re.compile(r"^(.+?) belongs? to (.+)$", re.IGNORECASE),
     "belongs_to", 1, 2, "en_belongs"),
    (re.compile(r"^(.+?) (?:is|are) related to (.+)$", re.IGNORECASE),
     "related_to", 1, 2, "en_related"),
    (re.compile(r"^(.+?) was discovered (?:in \d{3,4} )?by (.+)$",
                re.IGNORECASE), "discovered_by", 1, 2,
     "en_discovered_by"),
    (re.compile(r"^(.+?) was (?:written|developed|created|invented|"
                r"built|founded) (?:in \d{3,4} )?by (.+)$",
                re.IGNORECASE), "created_by", 1, 2, "en_created_by"),
    (re.compile(r"^(.+?) (?:lives|live) (?:exclusively |only )?in (.+)$", re.IGNORECASE),
     "located_in", 1, 2, "en_lives_in"),
    # generic copula last
    (re.compile(r"^(.+?) (?:is|are) (?:a|an|the) (.+)$", re.IGNORECASE),
     "is_a", 1, 2, "en_copula"),
    # plural copula without article: Dolphins are mammals
    (re.compile(r"^(.+?) are (.+)$", re.IGNORECASE),
     "is_a", 1, 2, "en_copula_plural"),
    # copula without article: It is Japan's economic center
    (re.compile(r"^(.+?) is (.+)$", re.IGNORECASE),
     "is_a", 1, 2, "en_copula_bare"),
)

# Common English adjective predicates: X are intelligent is a
# property, not is_a (same guard as Japanese na-adjectives).
_EN_ADJECTIVES = frozenset({
    "open", "closed", "intelligent", "important", "different",
    "similar", "available", "possible", "necessary", "common",
    "rare", "large", "small", "new", "old", "good", "bad",
    "true", "false", "ready", "able", "known", "famous",
})

_SENTENCE_RE = re.compile(r"[^。．.!！?？\n]+[。．.!！?？]?")
_APPOSITIVE_RE = re.compile(r"^(.+?)である(.+?)は(.+)$")


def _is_japanese(text: str) -> bool:
    return bool(re.search(r"[ぁ-んァ-ヶ一-龥]", text))


_SPECIFIC_PATTERNS = frozenset({
    "ja_classified", "ja_belongs", "ja_part_of", "ja_included_in",
    "ja_composed_of", "ja_located", "ja_causes", "ja_used_for",
    "ja_created_by", "en_classified", "en_located", "en_part_of",
    "en_consists", "en_causes", "en_used_for", "en_belongs",
    "en_discovered_by", "en_created_by", "ja_embedded_belongs",
    "ja_locative_appositive", "en_appositive", "en_refers_appositive",
    "ja_enumeration", "en_copula_located",
})


def _confidence(pattern: str, subject: str, obj: str,
                carried: bool) -> float:
    """Heuristic extraction confidence in [0.3, 0.95].

    Not a probability: a ranking score so callers can gate
    low-confidence prose triples (generic copula, carried
    subject, long noun phrases) out of the adjudication path.
    Calibrated only ordinally against the real-prose corpus.
    """
    score = 0.9 if pattern in _SPECIFIC_PATTERNS else 0.75
    if "omitted" in pattern or carried:
        score -= 0.1
    if len(subject) > 16:
        score -= 0.1
    if "の" in subject or "'s" in subject:
        score -= 0.1
    if len(obj) > 24:
        score -= 0.05
    if any(ch in obj for ch in "、,"):
        score -= 0.1
    return max(0.3, min(0.95, score))


def _claim(subject: str, relation: str, obj: str, polarity: int,
           modality: str, pattern: str, sentence: str,
           carried: bool = False) -> ProseClaim | None:
    if relation == "is_a" and (obj in _NA_ADJECTIVES
                               or obj.lower() in _EN_ADJECTIVES
                               or (obj.lower().split(" ")[0]
                                   in _EN_ADJECTIVES
                                   and (len(obj.split()) <= 2
                                        or obj.lower().split(" ")[1]
                                        in ("on", "in", "at", "for",
                                            "to")))):
        return None
    if not _valid(subject, obj):
        return None
    conf = _confidence(pattern, subject, obj, carried)
    return ProseClaim(Triple(subject, relation, obj,
                             confidence=conf),
                      polarity, modality, pattern, sentence, conf)


def _split_coordination_ja(obj: str) -> list[str]:
    """山梨県と静岡県 -> [山梨県, 静岡県] (short conjuncts only)."""
    parts = [p.strip() for p in re.split(r"と|および|や", obj)
             if p.strip()]
    if len(parts) > 1 and all(len(p) <= 12 for p in parts):
        return parts
    return [obj]


def _clean_subject_en(subject: str) -> str:
    subject = _clean_en(subject)
    # Leading participial/adverbial clause: "Lying at the head
    # of Tokyo Bay, Tokyo" -> "Tokyo".
    subject = re.sub(r",\s*(?:also known as|known as)[^,]+", "",
                     subject, flags=re.IGNORECASE)
    if "," in subject:
        tail = subject.rsplit(",", 1)[1].strip()
        if tail and len(tail.split()) <= 4:
            subject = tail
    # Trailing appositive already handled elsewhere; drop
    # relative-clause tails from the subject.
    subject = re.split(r"\b(?:which|that|who)\b", subject)[0].strip()
    return _clean_en(subject)


def _clean_object_en(obj: str) -> str:
    obj = re.sub(r"^(?:\d+|one|two|three|four|five|six|seven|"
                 r"eight|nine|ten)\s+", "", obj.strip(),
                 flags=re.IGNORECASE)
    obj = re.split(r",|\bwhich\b|\bthat\b|\bby which\b|\bevery\b", obj)[0]
    obj = re.sub(r"\s+(?:by|with|for|from)$", "", obj.strip())
    if len(obj) > 32:
        obj = re.split(r"\b(?:in|on|at)\b", obj)[0].strip()
    # "the Japanese island of Honshu" -> "Honshu"
    island = re.match(r"^(?:the )?(?:\w+ )?island of (.+)$", obj,
                      flags=re.IGNORECASE)
    if island:
        obj = island.group(1)
    return _clean_en(obj)


def _match_clause(clause: str, carried_subject: str,
                  sentence: str) -> list[ProseClaim]:
    """Match one clause; returns claims (possibly empty)."""
    clause = clause.strip(" 、,")
    if not clause:
        return []
    # Questions assert nothing.
    if clause.endswith(("か", "ですか", "ますか")) or "?" in clause \
            or "？" in clause:
        return []
    normalized, polarity, modality = _normalize(clause)
    claims: list[ProseClaim] = []
    # Topic comma: 富士山は、日本の活火山である -> 富士山は日本の…
    normalized = re.sub(r"は[、,]", "は", normalized)
    normalized = re.sub(r"\[\d+\]", "", normalized)

    def add(subject, relation, obj, pattern, carried=False):
        claim = _claim(subject, relation, obj, polarity, modality,
                       pattern, sentence, carried)
        if claim is not None:
            claims.append(claim)

    # --- Multi-relation real-prose constructions -------------------
    # Xは…Yに属するZである: belongs_to Y and is_a Z
    m = re.match(r"^(.+?)は(?:.+?[、,])?(?:あるいは)?(.+?)に属する"
                 r"(.+?)" + _COPULA + r"$", normalized)
    if m and _is_japanese(normalized):
        subject = _clean_ja(m.group(1))
        add(subject, "belongs_to", _clean_ja(m.group(2)),
            "ja_embedded_belongs")
        add(subject, "is_a", _clean_ja(m.group(3)),
            "ja_embedded_belongs")
        if claims:
            return claims
    # XはYにある、Z: located_in Y and is_a Z (no final copula)
    m = re.match(r"^(.+?)は(.+?)に(?:ある|位置する)[、,](.+?)$",
                 normalized)
    if m and _is_japanese(normalized):
        subject = _clean_ja(m.group(1))
        add(subject, "located_in", _clean_ja(m.group(2)),
            "ja_locative_appositive")
        add(subject, "is_a", _clean_ja(m.group(3)),
            "ja_locative_appositive")
        if claims:
            return claims
    # Xは、中心から、A、B、Cという層構造になっている: has_part each
    m = re.match(r"^(.+?)は(?:中心から[、,])?(.+?)という層構造に"
                 r"なっていると?$", normalized)
    if m and _is_japanese(normalized):
        subject = _clean_ja(m.group(1))
        for part in re.split(r"[、,]", m.group(2)):
            add(subject, "has_part", _clean_ja(part),
                "ja_enumeration")
        if claims:
            return claims
    # EN appositive: An ordinary bit, the binary digit ..., is ...
    m = re.match(r"^(?:a |an |the )?(.+?), (?:the|a|an) (.+?), "
                 r"(?:is|are) .+$", normalized, flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        add(_clean_subject_en(m.group(1)), "is_a",
            _clean_object_en(m.group(2)), "en_appositive")
        if claims:
            return claims
    # EN refers-to appositive: refers to X, a process that ...
    m = re.match(r"^.+? refers to (.+?), (?:a|an|the) (.+?) "
                 r"(?:that|which) .+$", normalized,
                 flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        add(_clean_en(m.group(1)), "is_a",
            _clean_object_en(m.group(2)), "en_refers_appositive")
        if claims:
            return claims
    # EN copula + located: is an active stratovolcano located on Y
    m = re.match(r"^(.+?) (?:is|are) (?:a|an|the) (.+?) located "
                 r"(?:in|on) (.+)$", normalized, flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        subject = _clean_subject_en(m.group(1))
        carried = subject.lower() in _EN_PRONOUNS
        if carried and carried_subject:
            subject = carried_subject
        add(subject, "is_a", _clean_object_en(m.group(2)),
            "en_copula_located", carried)
        add(subject, "located_in", _clean_object_en(m.group(3)),
            "en_copula_located", carried)
        if claims:
            return claims

    # Xとは、…Zをいう: definition with head noun Z
    m = re.match(r"^(.+?)とは[、,]?(?:.+?)([一-龥ァ-ヶー]{2,10}(?:過程|反応|現象|手法|方法|生物|動物|植物|物質|エネルギー))をいう$",
                 normalized)
    if m and _is_japanese(normalized):
        add(_clean_ja(m.group(1)), "is_a", _clean_ja(m.group(2)),
            "ja_towa_iu")
        if claims:
            return claims
    # Xは…Yに生息するZである: located_in Y and is_a Z
    m = re.match(r"^(.+?)は(?:.+?[、,])?(.+?)に(?:自然)?生息する"
                 r"(.+?)" + _COPULA + r"$", normalized)
    if m and _is_japanese(normalized):
        subject = _clean_ja(m.group(1))
        add(subject, "located_in", _clean_ja(m.group(2)),
            "ja_embedded_located")
        add(subject, "is_a", _clean_ja(m.group(3)),
            "ja_embedded_located")
        if claims:
            return claims
    # Appositive inside a clause: 原核生物であるシアノバクテリアが…
    m = re.search(r"(?:^|[、,や])([^、,はが]+?)である([^、,はが]+?)"
                  r"(?:が|は)", normalized)
    if m and _is_japanese(normalized) and not _APPOSITIVE_RE.match(
            normalized):
        add(_clean_ja(m.group(2)), "is_a", _clean_ja(m.group(1)),
            "ja_appositive")
        if claims:
            return claims
    # EN members-of: are the only surviving members of X and Y
    m = re.match(r"^(.+?) (?:is|are) (?:the )?(?:only )?"
                 r"(?:surviving )?members? of (.+)$", normalized,
                 flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        subject = _clean_subject_en(m.group(1))
        carried = subject.lower() in _EN_PRONOUNS
        if carried and carried_subject:
            subject = carried_subject
        for part in re.split(r" and ", m.group(2)):
            obj = _clean_object_en(part)
            obj = re.sub(r"^(?:the )?(?:family|order|genus|class) ",
                         "", obj, flags=re.IGNORECASE)
            add(subject, "belongs_to", obj, "en_members_of",
                carried)
        if claims:
            return claims
    # EN scattered throughout A, B, and C: located_in each
    m = re.match(r"^(.+?) (?:is|are) (?:scattered|distributed) "
                 r"throughout (.+)$", normalized, flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        subject = _clean_subject_en(m.group(1))
        carried = subject.lower() in _EN_PRONOUNS
        if carried and carried_subject:
            subject = carried_subject
        for part in re.split(r",\s*(?:and\s*)?|\s+and\s+",
                             m.group(2)):
            if part.strip():
                add(subject, "located_in", _clean_object_en(part),
                    "en_scattered", carried)
        if claims:
            return claims
    # EN copula + endemic to: is a bear species endemic to China
    m = re.match(r"^(.+?) (?:is|are) (?:a|an|the) (.+?) endemic "
                 r"to (.+)$", normalized, flags=re.IGNORECASE)
    if m and not _is_japanese(normalized):
        subject = _clean_subject_en(m.group(1))
        carried = subject.lower() in _EN_PRONOUNS
        if carried and carried_subject:
            subject = carried_subject
        add(subject, "is_a", _clean_object_en(m.group(2)),
            "en_copula_located", carried)
        add(subject, "located_in", _clean_object_en(m.group(3)),
            "en_copula_located", carried)
        if claims:
            return claims

    # Appositive definition: 哺乳類であるクジラは海に生息する
    appositive = _APPOSITIVE_RE.match(normalized)
    if appositive and "は" not in appositive.group(1):
        category = _clean_ja(appositive.group(1))
        subject = _clean_ja(appositive.group(2))
        rest = appositive.group(3)
        if _valid(subject, category):
            add(subject, "is_a", category, "ja_appositive")
            claims.extend(_match_clause(
                f"{subject}は{rest}", subject, sentence))
            return claims

    patterns = _JA_PATTERNS if _is_japanese(normalized) else _EN_PATTERNS
    clean = _clean_ja if _is_japanese(normalized) else _clean_en
    for pattern, relation, subj_group, obj_group, name in patterns:
        match = pattern.match(normalized)
        if not match:
            continue
        carried = subj_group == 0
        if carried:
            subject = carried_subject
        else:
            raw_subject = match.group(subj_group)
            subject = clean(raw_subject) if _is_japanese(normalized) \
                else _clean_subject_en(raw_subject)
            # Pronoun subject resolvable to the carried subject.
            if (subject in _JA_PRONOUNS
                    or subject.lower() in _EN_PRONOUNS) \
                    and carried_subject:
                subject = carried_subject
                carried = True
        obj = clean(match.group(obj_group))
        if not _is_japanese(normalized):
            obj = _clean_object_en(obj)
            if relation == "belongs_to":
                obj = re.sub(r"^(?:the )?(?:family|order|genus|"
                             r"class) ", "", obj,
                             flags=re.IGNORECASE)
        else:
            # Object head: drop leading enumeration fragments
            # left by clause splitting (あるいは… etc.).
            obj = re.sub(r"^(?:あるいは|または)", "", obj)
        if relation == "is_a" and (obj in _NA_ADJECTIVES
                                   or obj.lower() in _EN_ADJECTIVES):
            return []
        # Coordinated objects: 山梨県と静岡県に跨る / capital and
        # most populous city of Japan (shared suffix restored).
        if _is_japanese(normalized) and relation in (
                "located_in", "belongs_to", "part_of"):
            for part in _split_coordination_ja(obj):
                add(subject, relation, part, name, carried)
        elif not _is_japanese(normalized) and relation == "is_a" and " and " in obj:
            parts = [p.strip() for p in obj.split(" and ") if p.strip()]
            suffix = ""
            tail = re.search(r"\bof ([A-Z][\w ]+)$", parts[-1]) \
                if parts else None
            if tail and " of " not in parts[0]:
                suffix = f" of {tail.group(1)}"
            for i, part in enumerate(parts):
                add(subject, relation,
                    _clean_object_en(part + (suffix if i == 0 else "")),
                    name, carried)
        else:
            add(subject, relation, obj, name, carried)
        return claims
    return claims


def extract_prose_claims(text: str, topic: str = "") -> list[ProseClaim]:
    """Extract claims (with polarity/modality) from prose text.

    ``topic`` supplies the subject for omitted-subject sentences
    (e.g. a page title).  The last explicit subject is carried
    across sentences/clauses for zero-pronoun continuation.
    """
    claims: list[ProseClaim] = []
    carried = topic.strip()
    for sentence_match in _SENTENCE_RE.finditer(text):
        sentence = sentence_match.group(0).strip()
        core = sentence.strip("。．.!！?？ \n")
        if not core:
            continue
        if sentence.endswith(("?", "？")):
            continue
        # Whole sentence first (real prose puts 、 inside the
        # subject/object: 富士山は、日本の活火山である), then
        # clause chaining (パンダは哺乳類に分類され、中国に生息する)
        # for predicates the whole-sentence patterns miss.
        # Subject-fragment claims from clause splitting (あるい
        # is_a …) are suppressed by requiring a clause claim's
        # subject to be the carried subject or a plausible noun
        # phrase, not a connective fragment.
        variants = [core]
        if _is_japanese(core):
            variants += [c for c in re.split(r"[、,]", core)
                         if c.strip()]
            # Subject reconstruction: Xは、…、predicate
            topic_match = re.match(r"^(.+?)は[、,](.+)$", core)
            if topic_match:
                variants.append(
                    f"{topic_match.group(1)}は{topic_match.group(2)}")
        sentence_claims: list[ProseClaim] = []
        local_carried = carried
        for clause in variants:
            for claim in _match_clause(clause, local_carried,
                                       sentence):
                if claim.triple.subject in (
                        "あるい", "あるいは", "または", "そして",
                        "しかし", "また", "一方"):
                    continue
                sentence_claims.append(claim)
                local_carried = claim.triple.subject
        # Restore textual order (whole-sentence variants match
        # later predicates before clause variants match earlier
        # ones).
        def _pos(claim):
            idx = sentence.find(claim.triple.obj)
            return idx if idx >= 0 else len(sentence)
        sentence_claims.sort(key=_pos)
        for claim in sentence_claims:
            claims.append(claim)
            carried = claim.triple.subject
    # Deduplicate identical and containment-duplicate claims
    # (whole-sentence and clause variants of the same statement:
    # 東京 is_a 日本における…中心 twice, or a long-object variant
    # containing the clause variant's object).  Keep the shorter,
    # cleaner form.
    unique: list[ProseClaim] = []
    for claim in claims:
        duplicate_at = None
        for i, kept in enumerate(unique):
            if kept.triple.relation != claim.triple.relation or \
                    kept.polarity != claim.polarity or \
                    kept.modality != claim.modality:
                continue
            subj_overlap = kept.triple.subject in claim.triple.subject \
                or claim.triple.subject in kept.triple.subject
            obj_overlap = kept.triple.obj in claim.triple.obj \
                or claim.triple.obj in kept.triple.obj
            if subj_overlap and obj_overlap:
                duplicate_at = i
                break
        if duplicate_at is None:
            unique.append(claim)
        else:
            kept = unique[duplicate_at]
            if len(claim.triple.subject) + len(claim.triple.obj) < \
                    len(kept.triple.subject) + len(kept.triple.obj):
                unique[duplicate_at] = claim
    # Final textual order across the whole text.
    def _text_pos(claim):
        base = text.find(claim.sentence)
        idx = claim.sentence.find(claim.triple.obj)
        return (base if base >= 0 else len(text)) + \
            (idx if idx >= 0 else len(claim.sentence))
    unique.sort(key=_text_pos)
    return unique


def extract_prose(text: str, topic: str = "",
                  min_confidence: float = 0.0) -> list[Triple]:
    """Asserted positive triples only (negated/hedged excluded).

    ``min_confidence`` gates out low-confidence extractions
    (generic copula / carried subject / long noun phrases);
    the default keeps everything, preserving prior behaviour.
    """
    return [c.triple for c in extract_prose_claims(text, topic=topic)
            if c.is_asserted_fact and c.confidence >= min_confidence]


# ---------------------------------------------------------------------------
# Evaluation against a fixture (precision / recall, exact triple match
# after light normalization)
# ---------------------------------------------------------------------------


def _norm_key(triple: Triple) -> tuple[str, str, str]:
    def norm(term: str) -> str:
        term = re.sub(r"^(?:a|an|the)\s+", "", term.strip().lower())
        return re.sub(r"\s+", " ", term)
    return (norm(triple.subject), triple.relation, norm(triple.obj))


@dataclass(frozen=True)
class ExtractionScore:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    false_positive_triples: tuple[Triple, ...] = ()
    false_negative_triples: tuple[Triple, ...] = ()


def score_extraction(cases, extractor) -> ExtractionScore:
    """Score ``extractor(text, topic) -> list[Triple]`` on cases.

    Cases need ``.text``, ``.gold`` and ``.topic`` attributes
    (see ``prose_fixture.ProseCase``).  Exact-match scoring after
    lowercasing / article stripping; near-miss objects count as
    both a false positive and a false negative (stated, harsh).
    """
    tp = fp = fn = 0
    fp_triples: list[Triple] = []
    fn_triples: list[Triple] = []
    for case in cases:
        predicted = {_norm_key(t): t
                     for t in extractor(case.text, case.topic)}
        gold = {_norm_key(t): t for t in case.gold}
        for key, triple in predicted.items():
            if key in gold:
                tp += 1
            else:
                fp += 1
                fp_triples.append(triple)
        for key, triple in gold.items():
            if key not in predicted:
                fn += 1
                fn_triples.append(triple)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return ExtractionScore(precision, recall, f1, tp, fp, fn,
                           tuple(fp_triples), tuple(fn_triples))

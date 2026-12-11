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
long-distance dependencies, metaphor, and most real prose
constructions are missed; some matches will be wrong in ways
the fixture does not show.  Precision/recall are measured on
the held-out prose fixture (``prose_fixture.py``); real-web
behaviour is observed separately with no accuracy claim.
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
    return True


# ---------------------------------------------------------------------------
# Negation / hedging normalization (detect, then match the positive form)
# ---------------------------------------------------------------------------

_JA_HEDGES = (
    "可能性がある", "可能性もある", "かもしれない", "かも知れない",
    "とされることが多い", "とされている", "とされる",
    "と考えられている", "と考えられる", "ようである", "らしい",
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
)

_EN_PATTERNS: tuple[tuple[re.Pattern, str, int, int, str], ...] = (
    (re.compile(r"^(.+?) is classified as (?:a |an |the )?(.+)$",
                re.IGNORECASE), "is_a", 1, 2, "en_classified"),
    (re.compile(r"^(.+?) (?:is|are) (?:a )?(?:kind|type) of (.+)$",
                re.IGNORECASE), "is_a", 1, 2, "en_kind_of"),
    (re.compile(r"^(.+?) (?:is|are) located in (.+)$", re.IGNORECASE),
     "located_in", 1, 2, "en_located"),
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
    (re.compile(r"^(.+?) belongs to (.+)$", re.IGNORECASE),
     "belongs_to", 1, 2, "en_belongs"),
    (re.compile(r"^(.+?) (?:is|are) related to (.+)$", re.IGNORECASE),
     "related_to", 1, 2, "en_related"),
    (re.compile(r"^(.+?) was discovered by (.+)$", re.IGNORECASE),
     "discovered_by", 1, 2, "en_discovered_by"),
    (re.compile(r"^(.+?) was (?:written|developed|created|invented|"
                r"built|founded) by (.+)$", re.IGNORECASE),
     "created_by", 1, 2, "en_created_by"),
    (re.compile(r"^(.+?) (?:lives|live) in (.+)$", re.IGNORECASE),
     "located_in", 1, 2, "en_lives_in"),
    # generic copula last
    (re.compile(r"^(.+?) (?:is|are) (?:a|an|the) (.+)$", re.IGNORECASE),
     "is_a", 1, 2, "en_copula"),
    # plural copula without article: Dolphins are mammals
    (re.compile(r"^(.+?) are (.+)$", re.IGNORECASE),
     "is_a", 1, 2, "en_copula_plural"),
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

    # Appositive definition: 哺乳類であるクジラは海に生息する
    appositive = _APPOSITIVE_RE.match(normalized)
    if appositive and "は" not in appositive.group(1):
        category = _clean_ja(appositive.group(1))
        subject = _clean_ja(appositive.group(2))
        rest = appositive.group(3)
        if _valid(subject, category):
            claims.append(ProseClaim(
                Triple(subject, "is_a", category),
                polarity, modality, "ja_appositive", sentence))
            claims.extend(_match_clause(
                f"{subject}は{rest}", subject, sentence))
            return claims

    patterns = _JA_PATTERNS if _is_japanese(normalized) else _EN_PATTERNS
    clean = _clean_ja if _is_japanese(normalized) else _clean_en
    for pattern, relation, subj_group, obj_group, name in patterns:
        match = pattern.match(normalized)
        if not match:
            continue
        if subj_group == 0:
            subject = carried_subject
        else:
            subject = clean(match.group(subj_group))
            # Pronoun subject resolvable to the carried subject.
            if (subject in _JA_PRONOUNS
                    or subject.lower() in _EN_PRONOUNS) \
                    and carried_subject:
                subject = carried_subject
        obj = clean(match.group(obj_group))
        # English object: cut trailing subordinate material.
        if not _is_japanese(normalized):
            obj = re.split(r",|\bwhich\b|\bthat\b", obj)[0].strip()
            obj = _clean_en(obj)
        if relation == "is_a" and (obj in _NA_ADJECTIVES
                                   or obj.lower() in _EN_ADJECTIVES):
            return []
        if _valid(subject, obj):
            claims.append(ProseClaim(
                Triple(subject, relation, obj),
                polarity, modality, name, sentence))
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
        # Clause chaining: パンダは哺乳類に分類され、中国に生息する
        clauses = [c for c in re.split(r"[、,]", core) if c.strip()] \
            if _is_japanese(core) else [core]
        for clause in clauses:
            found = _match_clause(clause, carried, sentence)
            for claim in found:
                claims.append(claim)
                carried = claim.triple.subject
    # Deduplicate identical claims, preserving order.
    seen: set[tuple] = set()
    unique: list[ProseClaim] = []
    for claim in claims:
        key = (claim.triple.subject, claim.triple.relation,
               claim.triple.obj, claim.polarity, claim.modality)
        if key not in seen:
            seen.add(key)
            unique.append(claim)
    return unique


def extract_prose(text: str, topic: str = "") -> list[Triple]:
    """Asserted positive triples only (negated/hedged excluded)."""
    return [c.triple for c in extract_prose_claims(text, topic=topic)
            if c.is_asserted_fact]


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

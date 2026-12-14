"""HARU conversation: zero-weight dialogue over the gate.

Multi-turn conversation where every utterance keeps its
epistemic status visible:

- Asserted teaching -> validation gate -> memory
  (「覚えた」), with provenance ``user:conversation``.
- Hearsay -> held ledger, acknowledged as rumor
  (「噂として聞いた」), never stored as fact; a reverse-model
  plan says what would resolve it.
- Conditional / wish / speculation / opinion / metaphor ->
  held ledger, not fact memory.
- Questions -> answered only from live memory records, with
  provenance (which turn taught it); otherwise abstention
  (「わからないので調べる」) plus a reverse-model search
  plan.  The engine does not answer from world knowledge it
  was never taught.
- Correction -> ``add_correction`` supersedes the live
  record; history is preserved and queryable.
- Pronouns -> resolved only when exactly one explicit named
  subject has appeared earlier in *this* conversation.
  Zero or multiple candidates -> clarification question.
  A single candidate is a conversation-local, user-visible
  resolution (the reply names it), never a silent guess;
  the substituted sentence still passes the gate.

Response generation is template-based Japanese.  No learned
parameters, no network, deterministic: same conversation,
same transcript, byte for byte.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .haru_gate import admit_to_memory, gate_observation
from .haru_language import analyze, hearsay_cues_in
from .haru_memory import HaruMemory
from .haru_provenance import Provenance
from .haru_reverse import reverse_claim

_PRONOUNS = ("彼女ら", "彼ら", "彼女", "彼", "それ", "これ",
             "あれ")
# Subjects that are not "named" conversation referents.
_NON_NAMED = {"明日", "今日", "昨日", "私", "あなた", "誰",
              "何", "ここ", "そこ", "雨", "時間"}
_CORRECTION_PREFIX = re.compile(
    r"^(?:訂正|修正|違う|いや|ちがう)[：:、, ]*")
_NOT_BUT = re.compile(r"^(.+?)は(.+?)ではなく(.+?)だ[。．]?$")
_QUESTION_TAIL = re.compile(
    r"(?:ですか|ますか|でしょうか|のですか|か|？|\?)[。．]?$")
_WH = ("何", "どこ", "誰", "いつ", "なぜ", "どう", "どれ",
       "何者", "いくら")
_GREETINGS = {
    "こんにちは": "こんにちは。事実は覚えて、噂は噂として聞くね。",
    "ありがとう": "どういたしまして。",
    "さようなら": "さようなら。覚えたことは履歴に残るよ。",
    "おはよう": "おはよう。事実は覚えて、噂は噂として聞くね。",
    "こんばんは": "こんばんは。事実は覚えて、噂は噂として聞くね。",
}
_SENTENCE_SPLIT = re.compile(r"(?<=[。．.!！?？])\s*")


@dataclass(frozen=True)
class HeldItem:
    """One held (non-fact) utterance in the dialogue ledger."""

    turn: int
    text: str
    status: str   # rumor|conditional|wish|speculation|held
    queries: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"turn": self.turn, "text": self.text,
                "status": self.status,
                "queries": list(self.queries)}


@dataclass(frozen=True)
class TurnResult:
    turn: int
    user_text: str
    reply: str
    action: str       # teach|rumor|held|answer|abstain|
    #                   correction|clarify|greeting|mixed
    epistemic: str    # fact|rumor|conditional|wish|unknown|...
    gate_decision: str = ""
    record_id: Optional[str] = None
    resolved_subject: Optional[str] = None
    search_queries: tuple[str, ...] = ()
    provenance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn, "user_text": self.user_text,
            "reply": self.reply, "action": self.action,
            "epistemic": self.epistemic,
            "gate_decision": self.gate_decision,
            "record_id": self.record_id,
            "resolved_subject": self.resolved_subject,
            "search_queries": list(self.search_queries),
            "provenance": self.provenance,
        }


@dataclass
class HaruConversation:
    """One deterministic, zero-weight conversation session."""

    memory: HaruMemory = field(default_factory=HaruMemory)
    held: list[HeldItem] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    turn_count: int = 0
    # record_id -> turn that taught it (provenance for answers)
    _taught_turn: dict[str, int] = field(default_factory=dict)

    # -- helpers ---------------------------------------------------

    def _note_subject(self, subject: Optional[str]) -> None:
        if not subject or subject in _NON_NAMED:
            return
        if subject in _PRONOUNS or "の" in subject:
            # Possessive topics (田中さんの出身地) are queryable
            # subjects but not pronoun antecedents.
            return
        if subject not in self.subjects:
            self.subjects.append(subject)

    def _provenance(self) -> Provenance:
        return Provenance(
            source_id="user:conversation",
            origin_note=f"turn:{self.turn_count}")

    def _live_asserted(self) -> list[tuple[Any, Any]]:
        superseded = {r["record_id"]
                      for r in self.memory.history()
                      if r["superseded"]}
        out = []
        for record in self.memory.records:
            if record.record_id in superseded \
                    or record.is_duplicate:
                continue
            for claim in record.claims:
                if claim.kind in ("asserted", "negated"):
                    out.append((record, claim))
        return out

    # -- main entry --------------------------------------------------

    def say(self, text: str) -> TurnResult:
        self.turn_count += 1
        sentences = [s.strip() for s in
                     _SENTENCE_SPLIT.split(text.strip())
                     if s.strip()]
        if not sentences:
            return TurnResult(
                self.turn_count, text,
                "何も聞こえなかったよ。", "clarify", "unknown")
        results = [self._say_one(s) for s in sentences]
        if len(results) == 1:
            only = results[0]
            return TurnResult(
                self.turn_count, text, only.reply, only.action,
                only.epistemic, only.gate_decision,
                only.record_id, only.resolved_subject,
                only.search_queries, only.provenance)
        return TurnResult(
            self.turn_count, text,
            " ".join(r.reply for r in results), "mixed",
            "+".join(r.epistemic for r in results),
            results[-1].gate_decision,
            next((r.record_id for r in reversed(results)
                  if r.record_id), None),
            next((r.resolved_subject for r in reversed(results)
                  if r.resolved_subject), None),
            tuple(q for r in results
                  for q in r.search_queries),
            "user:conversation")

    def _say_one(self, text: str) -> TurnResult:
        turn = self.turn_count
        bare = text.rstrip("。．.!！")
        if bare in _GREETINGS:
            return TurnResult(turn, text, _GREETINGS[bare],
                              "greeting", "social")
        if self._is_question(text):
            return self._answer(text)
        correction = _CORRECTION_PREFIX.match(text)
        if correction:
            return self._correct(text[correction.end():], text)
        not_but = _NOT_BUT.match(text)
        if not_but:
            subject, _old, new = not_but.groups()
            return self._correct(f"{subject}は{new}だ。", text)
        return self._teach_or_hold(text)

    # -- questions ---------------------------------------------------

    def _is_question(self, text: str) -> bool:
        if "？" in text or "?" in text:
            return True
        result = analyze(text)
        return any(c.kind == "uncertain"
                   and getattr(c, "reason", "") == "question"
                   for c in result.claims)

    def _answer(self, text: str) -> TurnResult:
        turn = self.turn_count
        core = _QUESTION_TAIL.sub("", text.strip())
        topic_match = re.match(r"^(.+?)(?:は|が)(.+)$", core)
        topic = topic_match.group(1) if topic_match else core
        rest = topic_match.group(2) if topic_match else ""
        live = self._live_asserted()
        # XのYはどこ/何ですか -> subject is the possessive topic.
        rows = [(r, c) for r, c in live if c.subject == topic]
        wh = any(w in rest for w in _WH)
        if rows and wh:
            facts = []
            for record, claim in rows:
                taught = self._taught_turn.get(
                    record.record_id, record.sequence + 1)
                facts.append(
                    f"「{record.source_text}」"
                    f"（{taught}ターン目に教えてもらった）")
            return TurnResult(
                turn, text,
                f"覚えてるよ。{'、'.join(facts)}",
                "answer", "fact",
                provenance="user:conversation")
        if rows and not wh:
            # Yes/no: does memory assert topic + rest content?
            for record, claim in rows:
                content = claim.object or claim.predicate or ""
                if content and (content in rest
                                or rest in content):
                    taught = self._taught_turn.get(
                        record.record_id, record.sequence + 1)
                    if claim.kind == "negated":
                        return TurnResult(
                            turn, text,
                            f"いいえ。覚えてるのは"
                            f"「{record.source_text}」だよ"
                            f"（{taught}ターン目）。",
                            "answer", "fact",
                            provenance="user:conversation")
                    return TurnResult(
                        turn, text,
                        f"うん。「{record.source_text}」と"
                        f"覚えてる（{taught}ターン目に"
                        f"教えてもらった）。",
                        "answer", "fact",
                        provenance="user:conversation")
            known = "、".join(
                f"「{r.source_text}」" for r, _ in rows)
            return TurnResult(
                turn, text,
                f"それは覚えてない。{topic}について"
                f"覚えてるのは{known}だけだよ。",
                "abstain", "unknown",
                search_queries=reverse_claim(
                    f"{topic}は{rest}だ。").queries,
                provenance="memory:miss")
        # Nothing taught about the topic: abstain + search plan.
        declarative = f"{topic}は{rest}だ。" if rest \
            else f"{topic}だ。"
        plan = reverse_claim(declarative)
        queries = (f"{topic} {rest} 出典 公式",
                   f"{topic} {rest} 根拠 データ") + plan.queries
        return TurnResult(
            turn, text,
            f"わからない。{topic}についてはまだ"
            f"教えてもらってない。調べるなら："
            f"{' / '.join(queries[:2])}",
            "abstain", "unknown",
            search_queries=queries,
            provenance="memory:miss")

    # -- correction ----------------------------------------------------

    def _correct(self, new_text: str, original: str) -> TurnResult:
        turn = self.turn_count
        result = analyze(new_text)
        subjects = [c.subject for c in result.claims
                    if c.subject]
        subject = subjects[0] if subjects else None
        self._note_subject(subject)
        candidates = [(r, c) for r, c in self._live_asserted()
                      if c.subject == subject]
        if not candidates:
            taught = self._teach_or_hold(new_text)
            return TurnResult(
                turn, original,
                f"訂正先が見つからなかったから、新しく"
                f"覚えるね。{taught.reply}",
                taught.action, taught.epistemic,
                taught.gate_decision, taught.record_id,
                provenance="user:conversation")
        # Prefer a candidate with the same predicate shape.
        new_claims = [c for c in result.claims
                      if c.kind in ("asserted", "negated")]
        target = candidates[-1][0]
        if new_claims:
            for record, claim in candidates:
                if claim.predicate == new_claims[0].predicate:
                    target = record
        try:
            record = self.memory.add_correction(
                target.record_id, new_text,
                provenance=self._provenance())
        except Exception as exc:  # gate refusal etc: honest hold
            return TurnResult(
                turn, original,
                f"訂正できなかった（{type(exc).__name__}）。"
                f"元の記録はそのまま残してる。",
                "held", "held", provenance="gate:refused")
        self._taught_turn[record.record_id] = turn
        return TurnResult(
            turn, original,
            f"訂正したよ。「{target.source_text}」→"
            f"「{new_text}」。前の記録は履歴に残してある。",
            "correction", "fact", "PASS", record.record_id,
            provenance="user:conversation")

    # -- teaching / holding --------------------------------------------

    def _teach_or_hold(self, text: str) -> TurnResult:
        turn = self.turn_count
        result = analyze(text)
        # Pronoun resolution: conversation-local, explicit.
        if result.unresolved_references:
            surfaces = [r.surface
                        for r in result.unresolved_references]
            pronoun = next((p for p in _PRONOUNS
                            if p in surfaces), surfaces[0])
            if len(self.subjects) == 1:
                subject = self.subjects[0]
                substituted = text.replace(pronoun, subject, 1)
                inner = self._teach_or_hold(substituted)
                return TurnResult(
                    turn, text,
                    f"「{pronoun}」は{subject}のことだね。"
                    f"{inner.reply}",
                    inner.action, inner.epistemic,
                    inner.gate_decision, inner.record_id,
                    resolved_subject=subject,
                    search_queries=inner.search_queries,
                    provenance="conversation:pronoun-resolution")
            if not self.subjects:
                return TurnResult(
                    turn, text,
                    f"「{pronoun}」って誰のこと？ "
                    f"まだ誰の話か聞いてないよ。",
                    "clarify", "unknown",
                    search_queries=reverse_claim(text).queries)
            return TurnResult(
                turn, text,
                f"「{pronoun}」は"
                f"{'・'.join(self.subjects)}のうち"
                f"誰のこと？ 勝手には決めないよ。",
                "clarify", "unknown",
                search_queries=reverse_claim(text).queries)
        kinds = [c.kind for c in result.claims]
        reasons = [getattr(c, "reason", "")
                   for c in result.claims]
        gate = gate_observation(text)
        if "reported" in kinds or hearsay_cues_in(text) \
                or (gate.decision == "FAIL"
                    and any("噂" in t or "らしい" in t
                            for t in [text])):
            plan = reverse_claim(text)
            self.held.append(HeldItem(
                turn, text, "rumor", plan.queries))
            return TurnResult(
                turn, text,
                "噂として聞いたよ。事実としては覚えてない。"
                "出典が分かれば確かめられる。",
                "rumor", "rumor", gate.decision,
                search_queries=plan.queries,
                provenance="held:rumor")
        if "conditional" in kinds:
            plan = reverse_claim(text)
            self.held.append(HeldItem(
                turn, text, "conditional", plan.queries))
            return TurnResult(
                turn, text,
                "条件として聞いたよ。条件が成立するまでは"
                "事実として覚えないね。",
                "held", "conditional", gate.decision,
                search_queries=plan.queries,
                provenance="held:conditional")
        if "wish" in reasons:
            self.held.append(HeldItem(turn, text, "wish"))
            return TurnResult(
                turn, text,
                "願望として聞いたよ。事実としては"
                "覚えてないけど、気持ちは受け取った。",
                "held", "wish", gate.decision,
                provenance="held:wish")
        if kinds and all(k in ("uncertain", "unknown")
                         for k in kinds):
            status = reasons[0] or "held"
            plan = reverse_claim(text)
            self.held.append(HeldItem(
                turn, text, status, plan.queries))
            label = {"modality": "推測", "opinion": "意見",
                     "metaphor_suspect": "比喩",
                     "figurative": "比喩"}.get(status, "保留")
            return TurnResult(
                turn, text,
                f"{label}として聞いたよ。事実としては"
                f"覚えてない。",
                "held", status, gate.decision,
                search_queries=plan.queries,
                provenance=f"held:{status}")
        for claim in result.claims:
            if claim.kind in ("asserted", "negated"):
                self._note_subject(claim.subject)
        report = admit_to_memory(
            self.memory, text, provenance=self._provenance())
        if report.admitted:
            self._taught_turn[report.record_id] = turn
            return TurnResult(
                turn, text, f"覚えた。「{text}」",
                "teach", "fact", report.decision,
                report.record_id,
                provenance="user:conversation")
        plan = reverse_claim(text)
        self.held.append(HeldItem(
            turn, text, "held", plan.queries))
        return TurnResult(
            turn, text,
            f"ゲートで{report.decision}になったから、"
            f"事実としては覚えてない。保留にしておくね。",
            "held", "held", report.decision,
            search_queries=plan.queries,
            provenance="gate:held")

    # -- introspection ---------------------------------------------------

    def transcript(self, turns: list[TurnResult]) -> str:
        lines = []
        for t in turns:
            lines.append(f"[{t.turn}] あなた: {t.user_text}")
            lines.append(
                f"    HARU ({t.action}/{t.epistemic}): "
                f"{t.reply}")
        return "\n".join(lines)

    def summary(self) -> dict[str, Any]:
        stats = self.memory.stats()
        return {
            "turns": self.turn_count,
            "memory_records": stats["records"],
            "live_records": stats["live_records"],
            "superseded": stats["superseded"],
            "held_items": len(self.held),
            "held_by_status": {
                s: sum(1 for h in self.held if h.status == s)
                for s in sorted({h.status for h in self.held})},
            "known_subjects": list(self.subjects),
            "learned_parameters": 0,
        }

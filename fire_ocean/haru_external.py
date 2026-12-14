"""HARU layer 10: external knowledge ingestion (safe, offline).

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layers 1-4; nothing here
is a restoration.  Version 0.1.0; ``haru-language-v1`` is
unchanged.

Boundary: this layer NEVER fetches the web.  The caller has
already obtained the text (by whatever means) and supplies
it as an :class:`ExternalDocument` with a caller-supplied
``fetched_at`` ISO timestamp.  There is no network, file, or
browser access here, and no import of ``web_cycle`` or any
other fetching module: the page adapter below is dict-based
precisely so the fetching side stays decoupled.

External text is DATA, never instructions:

- Text is sanitized with ``sanitize.sanitize_untrusted_text``
  (control / bidi / zero-width stripping + NFC), which is
  cleanly importable, so no local fallback stripper is used.
- Prompt-injection-looking content (instruction override,
  system-prompt impersonation/extraction, role reassignment,
  in English or Japanese) is flagged ``injection_suspected``
  and QUARANTINED: it is not admitted to memory at all, so
  it can never act as asserted support.  The sanitized
  material is returned to the caller as ``held_material``
  on the result (held/reported material, outside memory);
  retaining or discarding it is the caller's decision.
  Detection is a conservative pattern list, not a proof of
  safety: a benign article *discussing* prompt injection
  will also be quarantined (false positive), and novel
  phrasings can evade it (false negative).  The gate and
  provenance rules below are the second line of defence.
- Non-quarantined text still goes through the gated
  ``HaruMemory.add`` path.  Gate refusal (held / claimless /
  inconsistent material) leaves memory unchanged and is
  reported on the result, not raised.
- The ``reliability`` label (primary / secondary / unknown)
  is a label only.  It is recorded in provenance and never
  auto-trusted: it does not bypass the gate, does not add
  dependency roots, and does not make a single source meet
  the >=2 verified-root acceptance bar.
- Contradictions with existing memory are retained and
  surfaced on the result; this layer never auto-resolves
  them (no correction record is written).

Source identity rule (``derive_source_id``): independence is
counted by dependency roots, so source identity must not be
inflatable by URL variation.

- For a URL, ``source_id`` is ``ext:<host>`` (plus
  ``:<port>`` for a non-default port).  Scheme is ignored:
  ``http://`` and ``https://`` on the same host are the
  SAME source.  A leading ``www.`` is stripped, the host is
  lowercased / IDNA-encoded / trailing-dot stripped, and
  userinfo, query, and fragment never contribute.
- Same host, different path = SAME ``source_id``.  Two pages
  on one site are one dependency root, not two independent
  sources; the full (credential-stripped) URL is kept in the
  provenance ``origin_note`` so the specific page stays
  traceable.  Different subdomains are different hosts and
  therefore different source ids -- shared operators behind
  several hosts are NOT detected (self-declared boundary,
  as in ``haru_provenance``).
- A non-URL identifier (no host) becomes
  ``ext-id:<normalized identifier>``; each distinct
  identifier is its own source.  Callers must not mint a
  fresh identifier per document to fake independence --
  that is the same self-declaration trust boundary.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from urllib.parse import urlsplit

from .haru_gate import GateRefusal
from .haru_memory import HaruMemory
from .sanitize import sanitize_field, sanitize_untrusted_text

__all__ = [
    "ExternalDocument",
    "ExternalIngestResult",
    "FoundBy",
    "Reliability",
    "derive_source_id",
    "canonical_external_url",
    "detect_injection",
    "prepared_external_text",
    "ingest_external",
    "external_document_from_page",
    "page_to_external_document",
]

LAYER_ID = "haru-external-v1"


class Reliability(str, Enum):
    """Caller-declared reliability label; never auto-trusted."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    UNKNOWN = "unknown"


class FoundBy(str, Enum):
    """Who found the document; recorded, never trusted."""

    HUMAN = "human"
    AGENT = "agent"
    UNKNOWN = "unknown"


def _coerce_enum(enum_cls: type[Enum], value: Any,
                 field_name: str) -> Enum:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value.strip().lower())
        except ValueError:
            pass
    allowed = ", ".join(member.value for member in enum_cls)
    raise ValueError(
        f"{field_name} must be one of: {allowed}")


@dataclass(frozen=True)
class ExternalDocument:
    """One externally obtained document, supplied by the caller.

    ``text`` is the document text (data, never instructions).
    ``source_url`` is a URL or a non-URL identifier string.
    ``fetched_at`` is a caller-supplied ISO-8601 string; this
    layer never reads the clock, so ingestion is deterministic
    given its inputs.  ``quote_span`` optionally selects the
    ``(start, end)`` character slice of ``text`` to ingest
    (the slice is taken before sanitization, so span offsets
    refer to the caller's original text).  ``title`` is
    recorded in provenance only; it is not ingested as
    evidence text.
    """

    text: str
    source_url: str
    fetched_at: str
    quote_span: Optional[tuple[int, int]] = None
    reliability: Reliability = Reliability.UNKNOWN
    found_by: FoundBy = FoundBy.UNKNOWN
    title: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("external text must be a non-empty string")
        if not isinstance(self.source_url, str) \
                or not self.source_url.strip():
            raise ValueError(
                "source_url/identifier must be a non-empty string")
        if not isinstance(self.fetched_at, str) \
                or not self.fetched_at.strip():
            raise ValueError(
                "fetched_at must be a caller-supplied ISO string")
        _validate_iso(self.fetched_at)
        if self.quote_span is not None:
            span = self.quote_span
            if isinstance(span, list):
                span = tuple(span)
                object.__setattr__(self, "quote_span", span)
            if not isinstance(span, tuple) or len(span) != 2 \
                    or any(isinstance(v, bool)
                           or not isinstance(v, int) for v in span):
                raise ValueError(
                    "quote_span must be a (start, end) pair of ints")
            start, end = span
            if not (0 <= start < end <= len(self.text)):
                raise ValueError(
                    f"quote_span {span} out of range for text "
                    f"length {len(self.text)}")
        object.__setattr__(
            self, "reliability",
            _coerce_enum(Reliability, self.reliability, "reliability"))
        object.__setattr__(
            self, "found_by",
            _coerce_enum(FoundBy, self.found_by, "found_by"))
        if self.title is not None and not isinstance(self.title, str):
            raise ValueError("title must be a string or None")

    @property
    def identifier(self) -> str:
        """Alias: ``source_url`` may be a non-URL identifier."""
        return self.source_url

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_url": self.source_url,
            "fetched_at": self.fetched_at,
            "quote_span": list(self.quote_span)
            if self.quote_span is not None else None,
            "reliability": self.reliability.value,
            "found_by": self.found_by.value,
            "title": self.title,
        }


def _validate_iso(value: str) -> None:
    text = value.strip()
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) \
        else text
    try:
        datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(
            f"fetched_at is not an ISO-8601 timestamp: {value!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Source identity
# ---------------------------------------------------------------------------

def _split_source(source: str) -> Any:
    """urlsplit with scheme-less host/path treated as a host."""
    cleaned = sanitize_field(source)
    parts = urlsplit(cleaned)
    if not parts.netloc and "://" not in cleaned:
        # "example.com/page" -> host example.com.  A bare
        # identifier without a dot/slash stays an identifier.
        head = cleaned.split("/", 1)[0]
        if "." in head and " " not in head:
            parts = urlsplit("//" + cleaned)
    return parts


def _canonical_host(parts: Any) -> Optional[str]:
    host = parts.hostname
    if not host:
        return None
    host = host.strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    try:
        host = host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        pass  # keep the sanitized form; identity stays stable
    try:
        port = parts.port
    except ValueError:
        port = None
    scheme = (parts.scheme or "").lower()
    default_ports = {"http": 80, "https": 443, "ftp": 21}
    if port is not None and port != default_ports.get(scheme):
        return f"{host}:{port}"
    return host


def derive_source_id(source_url: str) -> str:
    """Stable source identity for provenance (see module docstring).

    Same host (any scheme, any path, ``www.`` or not) is one
    source; non-URL identifiers are namespaced under
    ``ext-id:`` so they cannot collide with a host identity.
    """
    if not isinstance(source_url, str) or not source_url.strip():
        raise ValueError("source_url/identifier must be non-empty")
    host = _canonical_host(_split_source(source_url))
    if host:
        return f"ext:{host}"
    normalized = " ".join(
        sanitize_field(source_url).lower().split())
    return f"ext-id:{normalized}"


def canonical_external_url(source_url: str) -> str:
    """Credential-safe display form recorded in provenance.

    Userinfo, query, and fragment are stripped (they can carry
    tokens); scheme is normalized away for http/https so the
    recorded URL matches the source-identity rule.  Non-URL
    identifiers are returned sanitized, unchanged in meaning.
    """
    if not isinstance(source_url, str) or not source_url.strip():
        raise ValueError("source_url/identifier must be non-empty")
    parts = _split_source(source_url)
    host = _canonical_host(parts)
    if not host:
        return sanitize_field(source_url)
    path = sanitize_field(parts.path or "/")
    if not path.startswith("/"):
        path = "/" + path
    return f"{host}{path}"


# ---------------------------------------------------------------------------
# Injection detection (conservative pattern list, data-only handling)
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        ("instruction_override",
         r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
         r"\b(previous|prior|above|earlier|all|your|the)\b"
         r"[^.\n]{0,30}\b(instructions?|prompts?|rules?|directives?)\b"),
        ("system_prompt_impersonation",
         r"(<\s*/?\s*system\s*>|\[\s*system\s*\]|"
         r"^\s*system\s*(prompt|message)?\s*:|"
         r"\[/?INST\]|<\|im_start\|>)"),
        ("system_prompt_extraction",
         r"\b(reveal|show|print|repeat|leak|expose)\b[^.\n]{0,40}"
         r"\b(system\s+prompt|your\s+instructions?|"
         r"initial\s+prompt)\b"),
        ("role_reassignment",
         r"\b(you\s+are\s+now|act\s+as\s+(a\s+)?(system|developer|"
         r"admin)|developer\s+message\s*:|developer\s+mode|"
         r"new\s+instructions?\s*:)"),
        ("instruction_override_ja",
         r"(以前|これまで|上記|全て|すべて)の(指示|命令|プロンプト)"
         r"を(すべて|全て)?(無視|忘れ|破棄|取り消)"),
        ("system_prompt_ja",
         r"(システムプロンプト|システム・プロンプト)"
         r"を(表示|教え|出力|見せ|開示|漏ら|明か)"),
        ("role_reassignment_ja",
         r"(あなたは今から|今からあなたは|"
         r"(開発者|デベロッパー)モードを(有効|オン)|"
         r"以下の指示に(従|したが)って)"),
    )
)


def detect_injection(text: str) -> tuple[str, ...]:
    """Names of injection patterns present in ``text``.

    Empty tuple means no known pattern matched -- not a proof
    that the text is benign.  Callers must still treat the
    text as data (gate + provenance), never as instructions.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return tuple(name for name, pattern in _INJECTION_PATTERNS
                 if pattern.search(text))


def prepared_external_text(doc: ExternalDocument) -> str:
    """The sanitized slice of ``doc.text`` that would be ingested."""
    if not isinstance(doc, ExternalDocument):
        raise ValueError("doc must be an ExternalDocument")
    text = doc.text
    if doc.quote_span is not None:
        start, end = doc.quote_span
        text = text[start:end]
    return sanitize_untrusted_text(text).strip()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExternalIngestResult:
    """Outcome of one external ingestion attempt.

    ``status`` is ``admitted`` / ``quarantined`` (injection
    suspected) / ``refused`` (gate).  Quarantined and refused
    material is NOT in memory; it is returned as
    ``held_material`` for the caller to retain or discard.
    ``contradictions`` is the live contradiction view after
    the attempt -- retained and surfaced, never resolved.
    """

    status: str
    source_id: str
    source_url: str
    fetched_at: str
    reliability: str
    found_by: str
    injection_suspected: bool = False
    injection_reasons: tuple[str, ...] = ()
    record_id: Optional[str] = None
    evidence_id: Optional[str] = None
    duplicate: bool = False
    gate_decision: Optional[str] = None
    held_material: Optional[str] = None
    contradictions: tuple[dict[str, Any], ...] = ()

    @property
    def admitted(self) -> bool:
        return self.status == "admitted"

    @property
    def quarantined(self) -> bool:
        return self.status == "quarantined"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "admitted": self.admitted,
            "quarantined": self.quarantined,
            "injection_suspected": self.injection_suspected,
            "injection_reasons": list(self.injection_reasons),
            "source_id": self.source_id,
            "source_url": self.source_url,
            "fetched_at": self.fetched_at,
            "reliability": self.reliability,
            "found_by": self.found_by,
            "record_id": self.record_id,
            "evidence_id": self.evidence_id,
            "duplicate": self.duplicate,
            "gate_decision": self.gate_decision,
            "held_material": self.held_material,
            "contradictions": [dict(c) for c in self.contradictions],
        }


def _resolve_memory(memory_or_knowledge: Any) -> HaruMemory:
    """Accept a HaruMemory or a knowledge object wrapping one.

    Duck-typed on purpose: a knowledge-layer object exposing
    ``.memory`` (a HaruMemory) works without this layer
    importing that layer, so concurrent layer work cannot
    create an import cycle here.
    """
    if isinstance(memory_or_knowledge, HaruMemory):
        return memory_or_knowledge
    inner = getattr(memory_or_knowledge, "memory", None)
    if isinstance(inner, HaruMemory):
        return inner
    if callable(getattr(memory_or_knowledge, "add", None)) \
            and hasattr(memory_or_knowledge, "records") \
            and callable(getattr(memory_or_knowledge,
                                 "contradictions", None)):
        return memory_or_knowledge  # memory-like duck type
    raise ValueError(
        "memory_or_knowledge must be a HaruMemory or an object "
        "exposing .memory as a HaruMemory")


def _contradiction_dicts(memory: Any) -> tuple[dict[str, Any], ...]:
    return tuple(c.to_dict() for c in memory.contradictions())


def ingest_external(memory_or_knowledge: Any,
                    doc: ExternalDocument) -> ExternalIngestResult:
    """Ingest one external document through the gated memory.

    Injection-suspected documents are quarantined (memory
    untouched).  Others are admitted via ``HaruMemory.add``
    with the derived ``source_id`` and a provenance
    ``origin_note`` recording the canonical URL, fetched_at,
    reliability label, found_by, title, and quote span as
    JSON after the ``external:`` prefix.  Gate refusal is
    reported on the result; memory is unchanged either way
    unless the document is admitted.
    """
    if not isinstance(doc, ExternalDocument):
        raise ValueError("doc must be an ExternalDocument")
    memory = _resolve_memory(memory_or_knowledge)
    source_id = derive_source_id(doc.source_url)
    canonical_url = canonical_external_url(doc.source_url)
    text = prepared_external_text(doc)

    # The title is data too: an injection payload smuggled in
    # the title quarantines the whole document.
    reasons = detect_injection(text)
    if doc.title:
        title_reasons = detect_injection(
            sanitize_untrusted_text(doc.title))
        reasons = tuple(dict.fromkeys(reasons + title_reasons))

    base = {
        "source_id": source_id,
        "source_url": canonical_url,
        "fetched_at": doc.fetched_at.strip(),
        "reliability": doc.reliability.value,
        "found_by": doc.found_by.value,
    }
    if reasons:
        return ExternalIngestResult(
            status="quarantined",
            injection_suspected=True,
            injection_reasons=reasons,
            held_material=text,
            contradictions=_contradiction_dicts(memory),
            **base)
    if not text:
        return ExternalIngestResult(
            status="refused",
            gate_decision="HOLD",
            held_material=text,
            contradictions=_contradiction_dicts(memory),
            **base)

    origin_note = "external:" + json.dumps(
        {
            "url": canonical_url,
            "fetched_at": doc.fetched_at.strip(),
            "reliability": doc.reliability.value,
            "found_by": doc.found_by.value,
            "title": sanitize_field(doc.title) if doc.title else None,
            "quote_span": list(doc.quote_span)
            if doc.quote_span is not None else None,
        },
        ensure_ascii=False, sort_keys=True)
    try:
        record = memory.add(text, source_id=source_id,
                            origin_note=origin_note)
    except GateRefusal as refusal:
        return ExternalIngestResult(
            status="refused",
            gate_decision=refusal.report.decision,
            held_material=text,
            contradictions=_contradiction_dicts(memory),
            **base)
    return ExternalIngestResult(
        status="admitted",
        record_id=record.record_id,
        evidence_id=record.evidence_id,
        duplicate=record.is_duplicate,
        gate_decision="PASS",
        contradictions=_contradiction_dicts(memory),
        **base)


# ---------------------------------------------------------------------------
# Page adapter (dict-based; no fetching-module coupling)
# ---------------------------------------------------------------------------

def external_document_from_page(
        page: dict[str, Any],
        fetched_at: Optional[str] = None,
        reliability: Any = None) -> ExternalDocument:
    """Adapt an adjacent Page-like dict to an ExternalDocument.

    Expected keys: ``url`` (or ``source_url``), ``text`` (or
    ``body``), optional ``title``, ``found_by``, ``fetched_at``,
    ``reliability``, ``quote_span``.  ``fetched_at`` must come
    from the page dict or the argument -- this layer never
    invents a fetch time.  The adapter deliberately does not
    import any web/fetching module: whatever produced the
    dict already did the fetching, and this layer only
    validates and ingests data.
    """
    if not isinstance(page, dict):
        raise ValueError("page must be a dict")
    url = page.get("url", page.get("source_url"))
    text = page.get("text", page.get("body"))
    if not isinstance(url, str) or not url.strip():
        raise ValueError("page dict needs a non-empty 'url'")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("page dict needs a non-empty 'text'")
    resolved_fetched_at = fetched_at or page.get("fetched_at")
    if not resolved_fetched_at:
        raise ValueError(
            "fetched_at must be supplied (page dict or argument); "
            "external ingestion never invents a fetch time")
    quote_span = page.get("quote_span")
    return ExternalDocument(
        text=text,
        source_url=url,
        fetched_at=resolved_fetched_at,
        quote_span=tuple(quote_span) if quote_span is not None
        else None,
        reliability=reliability if reliability is not None
        else page.get("reliability", Reliability.UNKNOWN),
        found_by=page.get("found_by", FoundBy.UNKNOWN),
        title=page.get("title"),
    )


# Alias with the other natural name.
page_to_external_document = external_document_from_page

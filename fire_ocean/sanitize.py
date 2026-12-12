"""Sanitization for attacker-controlled text.

Everything fetched from the web (page bodies, search snippets,
titles, source URLs) and everything typed into the local UI is
untrusted.  Beyond HTML escaping at render time, three classes of
characters are dangerous even in plain-text contexts:

- C0/C1 control characters (incl. ESC): terminal escape injection
  when audit logs / triples are printed, and log forging via
  embedded newlines in single-line fields;
- bidirectional controls (U+202A-202E, U+2066-2069, U+200E/200F,
  U+061C): visual spoofing of entity names and source labels in
  the Browser UI (Trojan-Source style);
- zero-width characters (U+200B-200D, U+FEFF, U+00AD): invisible
  differences between otherwise identical-looking entities, which
  would split one concept into two graph nodes (or hide a
  lookalike).

``sanitize_untrusted_text`` strips those (keeping tab/newline for
multi-line page text) and NFC-normalizes so canonically equal
strings compare equal.  ``has_dangerous_chars`` is the reject-side
check for short identity fields (triple subject/relation/object,
UI form fields) where silently mutating the value would be worse
than refusing it.
"""

from __future__ import annotations

import unicodedata

_DANGEROUS = frozenset(
    [chr(c) for c in range(0x00, 0x20) if chr(c) not in "\t\n"]
    + [chr(c) for c in range(0x7F, 0xA0)]
    + ["\u00ad", "\u061c", "\u180e",
       "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
       "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
       "\u2060", "\u2066", "\u2067", "\u2068", "\u2069",
       "\ufeff", "\ufff9", "\ufffa", "\ufffb"])
_STRIP_TABLE = {ord(c): None for c in _DANGEROUS}


def has_dangerous_chars(text: str) -> bool:
    """True if ``text`` carries control/bidi/zero-width characters."""
    return any(c in _DANGEROUS for c in text)


def sanitize_untrusted_text(text: str) -> str:
    """Strip dangerous characters and NFC-normalize untrusted text."""
    if not isinstance(text, str):
        text = str(text)
    return unicodedata.normalize("NFC", text.translate(_STRIP_TABLE))


def sanitize_field(text: str) -> str:
    """Single-line variant: also collapses newlines/tabs to spaces.

    For identity fields and log lines, where an embedded newline
    would forge extra log entries or break the one-line audit
    format.
    """
    cleaned = sanitize_untrusted_text(text)
    return " ".join(cleaned.split())

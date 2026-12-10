"""Stage 7 real information sources: Wikipedia-scale, not just the fixture.

The simulated corpus in ``web_cycle.py`` is a deterministic test
fixture -- a handful of pages.  Real use needs massive information,
so this module provides pluggable real sources with the same
``term -> list[Page]`` shape:

- ``WikipediaSource``: Japanese/English Wikipedia via the official
  API (``list=search`` + ``prop=extracts``), proper User-Agent,
  a minimum interval between requests (rate-limit respect), and a
  response cache in a local cache directory outside the repository
  (``~/.cache/fire-ocean/wikipedia/`` by default).  Any network or
  parse failure returns ``[]`` -- the cycle degrades to "not learned"
  instead of crashing.
- ``LocalCorpusSource``: a directory of ``.txt`` files (title = file
  stem) or a JSONL file of ``{"title": ..., "text": ...}`` records,
  for ingesting massive local corpora/dumps without network.  It
  streams: only a title -> path/offset index is kept, texts are read
  on demand, never all loaded into memory.
- ``bulk_ingest``: run the Stage 7 cycle over many seed terms and
  report measured scale (terms processed, triples added,
  contradictions corrected, elapsed time).

Extraction limits still apply: pattern-based definitional sentences
only, so real Wikipedia prose yields far fewer triples per page than
the simulated fixture.  That gap is measured and reported, not hidden.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .web_cycle import KnowledgeCycle, Page

USER_AGENT = ("FireOcean/0.1 (personal research prototype; "
              "https://github.com/zenoamo/fire-ocean)")


_WIKITEXT_PATTERNS = [
    (re.compile(r"\{\{[^{}]*\}\}"), ""),          # templates {{...}}
    (re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]"), r"\1"),  # [[a|b]] -> b
    (re.compile(r"\[(?:https?://\S+)\s+([^\]]+)\]"), r"\1"),
    (re.compile(r"<ref[^>]*>.*?</ref>", re.S), ""),
    (re.compile(r"<[^>]+>"), ""),
    (re.compile(r"^=+\s*(.*?)\s*=+$", re.M), r"\1"),  # headings
    (re.compile(r"'{2,}"), ""),                       # bold/italic marks
]


def clean_text(text: str) -> str:
    """Strip residual wikitext/HTML markup, leaving plain terms.

    Extracts are requested as plain text (explaintext), but residual
    markup still leaks through; graph triples must contain clean
    terms, never [[links]] or {{templates}}.
    """
    for pattern, repl in _WIKITEXT_PATTERNS:
        text = pattern.sub(repl, text)
    return html_lib.unescape(text)


def default_cache_dir() -> Path:
    base = os.environ.get(
        "FIRE_OCEAN_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "fire-ocean"))
    return Path(base)


class WikipediaSource:
    """Wikipedia API source with caching and rate-limit respect."""

    def __init__(self, lang: str = "ja", cache_dir: Path | None = None,
                 min_interval: float = 1.0, max_results: int = 3,
                 timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        self.lang = lang
        self.cache_dir = (cache_dir if cache_dir is not None
                          else default_cache_dir() / "wikipedia")
        self.min_interval = float(min_interval)
        self.max_results = int(max_results)
        self.timeout = float(timeout)
        self._opener = opener or urllib.request.urlopen
        self._last_request = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    # -- HTTP with cache + rate limit ------------------------------------
    def _api(self, params: dict) -> dict | None:
        params = {**params, "format": "json"}
        url = (f"https://{self.lang}.wikipedia.org/w/api.php?"
               + urllib.parse.urlencode(params))
        cache_file = self.cache_dir / (
            hashlib.sha256(url.encode()).hexdigest() + ".json")
        if cache_file.exists():
            self.cache_hits += 1
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass  # corrupt cache: refetch
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT})
        try:
            self._last_request = time.monotonic()
            self.requests_made += 1
            with self._opener(request, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None  # offline / API error: graceful, no crash
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False),
                                  encoding="utf-8")
        except OSError:
            pass
        return payload

    # -- source interface --------------------------------------------------
    def __call__(self, term: str) -> list[Page]:
        search = self._api({
            "action": "query", "list": "search", "srsearch": term,
            "srlimit": str(self.max_results),
        })
        if not search:
            return []
        titles = [hit["title"] for hit in
                  search.get("query", {}).get("search", [])]
        if not titles:
            return []
        extracts = self._api({
            "action": "query", "prop": "extracts", "explaintext": "1",
            "exintro": "1", "exlimit": "max",
            "titles": "|".join(titles),
        })
        if not extracts:
            return []
        pages = []
        for page in extracts.get("query", {}).get("pages", {}).values():
            text = (page.get("extract") or "").strip()
            if text:
                title = page.get("title", term)
                pages.append(Page(
                    f"https://{self.lang}.wikipedia.org/wiki/"
                    f"{urllib.parse.quote(title)}",
                    clean_text(text)[:20000]))
        return pages

    def category_members(self, category: str,
                         limit: int = 100) -> list[str]:
        """Article titles in a Wikipedia category (bulk seed terms)."""
        payload = self._api({
            "action": "query", "list": "categorymembers",
            "cmtitle": f"Category:{category}", "cmtype": "page",
            "cmlimit": str(min(limit, 500)),
        })
        if not payload:
            return []
        return [m["title"] for m in
                payload.get("query", {}).get("categorymembers", [])]


class LocalCorpusSource:
    """Streaming local corpus: directory of .txt, or JSONL {title, text}.

    Only a title index is held in memory; document texts are read on
    demand, so corpora far larger than RAM can be ingested term by term.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._files: dict[str, Path] = {}
        self._offsets: dict[str, int] = {}
        if self.path.is_dir():
            for file in sorted(self.path.rglob("*.txt")):
                self._files.setdefault(file.stem, file)
        elif self.path.suffix == ".jsonl":
            with open(self.path, "rb") as fh:
                while True:
                    offset = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        title = json.loads(line)["title"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    self._offsets.setdefault(title, offset)
        else:
            raise ValueError(
                "LocalCorpusSource needs a directory of .txt files "
                "or a .jsonl file of {title, text} records")

    def __len__(self) -> int:
        return len(self._files) + len(self._offsets)

    def titles(self) -> list[str]:
        return sorted(set(self._files) | set(self._offsets))

    def __call__(self, term: str) -> list[Page]:
        if term in self._files:
            try:
                text = self._files[term].read_text(
                    encoding="utf-8", errors="ignore")
            except OSError:
                return []
            return [Page(str(self._files[term]), text[:20000])]
        if term in self._offsets:
            try:
                with open(self.path, "rb") as fh:
                    fh.seek(self._offsets[term])
                    record = json.loads(fh.readline())
            except (OSError, ValueError):
                return []
            text = clean_text(str(record.get("text", "")))[:20000]
            return [Page(f"{self.path}#{term}", text)] if text else []
        return []


@dataclass
class IngestReport:
    terms_processed: int = 0
    terms_learned: int = 0
    pages_fetched: int = 0
    triples_added: int = 0
    contradictions_corrected: int = 0
    elapsed_seconds: float = 0.0

    @property
    def terms_per_second(self) -> float:
        return (self.terms_processed / self.elapsed_seconds
                if self.elapsed_seconds > 0 else 0.0)


def bulk_ingest(cycle: KnowledgeCycle, terms: Iterable[str],
                found_by: str = "agent",
                correct_each: bool = False) -> IngestReport:
    """Run the Stage 7 learning step over many seed terms.

    Contradiction correction runs once at the end by default (it is
    O(graph)); pass ``correct_each=True`` for small term lists where
    immediate correction matters more than throughput.
    """
    report = IngestReport()
    start = time.monotonic()
    for term in terms:
        learned = cycle.learn_term(term, found_by=found_by)
        report.terms_processed += 1
        report.pages_fetched += learned.pages_fetched
        report.triples_added += len(learned.triples_added)
        if learned.triples_added:
            report.terms_learned += 1
        if correct_each:
            report.contradictions_corrected += len(
                cycle.correct_contradictions())
    if not correct_each:
        report.contradictions_corrected += len(
            cycle.correct_contradictions())
    report.elapsed_seconds = time.monotonic() - start
    return report


# ---------------------------------------------------------------------------
# More massive free sources (no API keys): anti-monoculture layer.
# Wikipedia alone would make everything Wikipedia-syntax / Wikipedia-
# style, so the Browser searches several independent sources and
# relations are normalized to the graph's own vocabulary
# (is_a / used_for / related_to), never copied source phrasing.
# ---------------------------------------------------------------------------

# Wikidata property -> normalized graph relation.
WIKIDATA_RELATIONS = {
    "P31": "is_a",        # instance of
    "P279": "is_a",       # subclass of
    "P366": "used_for",   # use
    "P101": "related_to",  # field of work
    "P921": "related_to",  # main subject
    "P135": "related_to",  # movement
}
_RELATION_SENTENCE = {
    "is_a": "{s}は{o}の一種である。",
    "used_for": "{s}は{o}に使われる。",
    "related_to": "{s}は{o}と関係する。",
}


class _ApiSource:
    """Shared cached/rate-limited JSON API plumbing."""

    def __init__(self, host: str, cache_name: str,
                 cache_dir: Path | None = None,
                 min_interval: float = 1.0, timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        self.host = host
        self.cache_dir = (cache_dir if cache_dir is not None
                          else default_cache_dir() / cache_name)
        self.min_interval = float(min_interval)
        self.timeout = float(timeout)
        self._opener = opener or urllib.request.urlopen
        self._last_request = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    def _api(self, params: dict) -> dict | None:
        params = {**params, "format": "json"}
        url = f"https://{self.host}/w/api.php?" + urllib.parse.urlencode(params)
        cache_file = self.cache_dir / (
            hashlib.sha256(url.encode()).hexdigest() + ".json")
        if cache_file.exists():
            self.cache_hits += 1
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT})
        try:
            self._last_request = time.monotonic()
            self.requests_made += 1
            with self._opener(request, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False),
                                  encoding="utf-8")
        except OSError:
            pass
        return payload


class WikidataSource(_ApiSource):
    """Structured relations from Wikidata, normalized to graph vocabulary.

    Emits definitional sentences in the graph's own relation words
    (is_a/used_for/related_to) so the same extractor consumes them;
    the source recorded in provenance is wikidata.org, keeping
    source monoculture visible.
    """

    def __init__(self, lang: str = "ja", **kw) -> None:
        super().__init__("www.wikidata.org", "wikidata", **kw)
        self.lang = lang

    def __call__(self, term: str) -> list[Page]:
        search = self._api({
            "action": "wbsearchentities", "search": term,
            "language": self.lang, "limit": "1",
        })
        hits = (search or {}).get("search", [])
        if not hits:
            return []
        qid = hits[0]["id"]
        entity = self._api({
            "action": "wbgetentities", "ids": qid,
            "props": "claims|labels", "languages": f"{self.lang}|en",
        })
        entities = (entity or {}).get("entities", {})
        claims = entities.get(qid, {}).get("claims", {})
        wanted: list[tuple[str, str]] = []  # (relation, value qid)
        for prop, relation in WIKIDATA_RELATIONS.items():
            for claim in claims.get(prop, [])[:3]:
                value = (claim.get("mainsnak", {})
                         .get("datavalue", {}).get("value", {}))
                if isinstance(value, dict) and value.get("id"):
                    wanted.append((relation, value["id"]))
        if not wanted:
            return []
        labels_payload = self._api({
            "action": "wbgetentities",
            "ids": "|".join(sorted({q for _, q in wanted})),
            "props": "labels", "languages": f"{self.lang}|en",
        })
        label_entities = (labels_payload or {}).get("entities", {})
        sentences = []
        for relation, value_qid in wanted:
            labels = label_entities.get(value_qid, {}).get("labels", {})
            label = (labels.get(self.lang) or labels.get("en")
                     or {}).get("value")
            if label:
                sentences.append(_RELATION_SENTENCE[relation].format(
                    s=term, o=clean_text(label)))
        if not sentences:
            return []
        return [Page(f"https://www.wikidata.org/wiki/{qid}",
                     "".join(sentences))]


class WiktionarySource(_ApiSource):
    """Definitions from Wiktionary (plain-text extracts, cleaned)."""

    def __init__(self, lang: str = "ja", **kw) -> None:
        super().__init__(f"{lang}.wiktionary.org", "wiktionary", **kw)
        self.lang = lang

    def __call__(self, term: str) -> list[Page]:
        payload = self._api({
            "action": "query", "prop": "extracts", "explaintext": "1",
            "exlimit": "max", "titles": term,
        })
        pages = []
        for page in (payload or {}).get("query", {}).get("pages", {}).values():
            text = clean_text((page.get("extract") or "").strip())
            if text:
                pages.append(Page(
                    f"https://{self.lang}.wiktionary.org/wiki/"
                    f"{urllib.parse.quote(term)}", text[:20000]))
        return pages


def fetch_url_text(url: str, timeout: float = 15.0,
                   opener: Callable | None = None) -> Page | None:
    """Generic web page -> readable plain text (tags/scripts stripped)."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT})
    try:
        with (opener or urllib.request.urlopen)(
                request, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw,
                 flags=re.S | re.I)
    text = clean_text(re.sub(r"<[^>]+>", "\n", raw))
    text = "\n".join(line.strip() for line in text.splitlines()
                     if line.strip())
    return Page(url, text[:20000]) if text else None


class MultiSource:
    """Search several independent sources; aggregate labeled pages.

    Each page's source stays attached to its triples in provenance,
    so if one source dominates the graph that monoculture is visible
    in the provenance stats instead of hidden.
    """

    def __init__(self, sources: list[tuple[str, Callable]]) -> None:
        self.sources = sources

    @property
    def label(self) -> str:
        return " + ".join(name for name, _ in self.sources) + " [real]"

    def __call__(self, term: str) -> list[Page]:
        pages: list[Page] = []
        for _name, source in self.sources:
            try:
                pages.extend(source(term))
            except Exception:
                continue  # one source down must not kill the search
        return pages


def available_sources() -> list[dict]:
    """Which search sources exist and whether each is usable now."""
    google = GoogleCSESource()
    return [
        {"name": "wikipedia(ja)", "available": True,
         "label": "wikipedia(ja) [real]"},
        {"name": "wikidata", "available": True,
         "label": "wikidata [real]"},
        {"name": "wiktionary(ja)", "available": True,
         "label": "wiktionary(ja) [real]"},
        {"name": "google-cse", "available": google.available,
         "label": google.status},
        {"name": "duckduckgo", "available": True,
         "label": DuckDuckGoSource().status},
        {"name": "simulated-fixture", "available": True,
         "label": "simulated fixture [offline test only]"},
    ]


def default_browser_source() -> MultiSource:
    """Browser default: Wiki sources + general web search (all real).

    Google CSE joins only when configured via environment variables;
    DuckDuckGo is the key-free general-web fallback.  The simulated
    fixture is never part of the default.
    """
    sources: list[tuple[str, Callable]] = [
        ("wikipedia(ja)", WikipediaSource(lang="ja")),
        ("wikidata", WikidataSource(lang="ja")),
        ("wiktionary(ja)", WiktionarySource(lang="ja")),
    ]
    google = GoogleCSESource()
    if google.available:
        sources.append(("google-cse", google))
    sources.append(("duckduckgo", DuckDuckGoSource()))
    return MultiSource(sources)


# ---------------------------------------------------------------------------
# General web search: beyond Wiki.
# - Google Programmable Search (Custom Search JSON API): the official
#   route.  Needs GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX in the
#   environment; never hardcode keys, never scrape Google HTML (ToS).
#   Unconfigured, it reports itself unavailable.
# - DuckDuckGo HTML endpoint: key-free fallback so general web search
#   works out of the box, labeled honestly as a fallback.
# ---------------------------------------------------------------------------


class GoogleCSESource:
    """Google Programmable Search adapter (official JSON API only)."""

    SETUP = ("set GOOGLE_CSE_API_KEY and GOOGLE_CSE_CX environment "
             "variables (Google Programmable Search Engine + Custom "
             "Search JSON API key)")

    def __init__(self, api_key: str | None = None,
                 cx: str | None = None, max_results: int = 5,
                 fetch_pages: bool = False, timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        # Keys come from the environment only; never hardcoded.
        self.api_key = api_key or os.environ.get("GOOGLE_CSE_API_KEY")
        self.cx = cx or os.environ.get("GOOGLE_CSE_CX")
        self.max_results = int(max_results)
        self.fetch_pages = fetch_pages
        self.timeout = float(timeout)
        self._opener = opener or urllib.request.urlopen

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.cx)

    @property
    def status(self) -> str:
        return ("google-cse [real]" if self.available
                else f"google-cse [unavailable: {self.SETUP}]")

    def __call__(self, term: str) -> list[Page]:
        if not self.available:
            return []
        query = urllib.parse.urlencode({
            "key": self.api_key, "cx": self.cx, "q": term,
            "num": str(min(self.max_results, 10)),
        })
        url = f"https://www.googleapis.com/customsearch/v1?{query}"
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT})
        try:
            with self._opener(request, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []
        pages = []
        for item in payload.get("items", []):
            link = item.get("link", "")
            snippet = clean_text(
                f"{item.get('title', '')}。{item.get('snippet', '')}")
            if self.fetch_pages and link:
                fetched = fetch_url_text(link, timeout=self.timeout,
                                         opener=self._opener)
                if fetched is not None:
                    pages.append(fetched)
                    continue
            if link and snippet:
                pages.append(Page(link, snippet))
        return pages


class DuckDuckGoSource:
    """Key-free general web search fallback (DuckDuckGo HTML endpoint).

    Labeled honestly as a fallback: results are title/snippet/URL
    from the HTML endpoint, rate-limited and cached like other
    sources.  Optionally fetches result pages for deeper extraction.
    """

    def __init__(self, cache_dir: Path | None = None,
                 min_interval: float = 2.0, max_results: int = 5,
                 fetch_pages: bool = False, timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        self.cache_dir = (cache_dir if cache_dir is not None
                          else default_cache_dir() / "duckduckgo")
        self.min_interval = float(min_interval)
        self.max_results = int(max_results)
        self.fetch_pages = fetch_pages
        self.timeout = float(timeout)
        self._opener = opener or urllib.request.urlopen
        self._last_request = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "duckduckgo [fallback web search]"

    def __call__(self, term: str) -> list[Page]:
        url = ("https://lite.duckduckgo.com/lite/?"
               + urllib.parse.urlencode({"q": term}))
        cache_file = self.cache_dir / (
            hashlib.sha256(url.encode()).hexdigest() + ".html")
        if cache_file.exists():
            self.cache_hits += 1
            raw = cache_file.read_text(encoding="utf-8", errors="ignore")
        else:
            wait = self.min_interval - (time.monotonic()
                                        - self._last_request)
            if wait > 0:
                time.sleep(wait)
            request = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT})
            try:
                self._last_request = time.monotonic()
                self.requests_made += 1
                with self._opener(request, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
            except Exception:
                return []
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(raw, encoding="utf-8")
            except OSError:
                pass
        pages = []
        if "result-link" not in raw:
            return []  # anomaly/block page or no results
        for match in re.finditer(
                r"href=['\"]([^'\"]+)['\"]\s+class=['\"]result-link['\"]"
                r"[^>]*>(.*?)</a>.*?class=['\"]result-snippet['\"]"
                r"[^>]*>(.*?)</td>",
                raw, flags=re.S):
            href = html_lib.unescape(match.group(1))
            # DDG wraps targets in a redirect: //duckduckgo.com/l/?uddg=
            parsed = urllib.parse.urlparse(
                "https:" + href if href.startswith("//") else href)
            target = urllib.parse.parse_qs(
                parsed.query).get("uddg", [href])[0]
            title = clean_text(re.sub(r"<[^>]+>", "", match.group(2)))
            snippet = clean_text(re.sub(r"<[^>]+>", "", match.group(3)))
            if self.fetch_pages and target.startswith("http"):
                fetched = fetch_url_text(target, timeout=self.timeout,
                                         opener=self._opener)
                if fetched is not None:
                    pages.append(fetched)
                    continue
            if target and snippet:
                pages.append(Page(target, f"{title}。{snippet}"))
            if len(pages) >= self.max_results:
                break
        return pages

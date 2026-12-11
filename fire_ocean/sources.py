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
import http.client
import ipaddress
import json
import re
import os
import secrets
import socket
import stat
import ssl
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .sanitize import sanitize_field, sanitize_untrusted_text
from .web_cycle import KnowledgeCycle, Page

USER_AGENT = ("FireOcean/0.1 (personal research prototype; "
              "https://github.com/zenoamo/fire-ocean)")

# Hard caps so a hostile or broken endpoint cannot exhaust memory:
# API JSON responses and fetched pages are read up to this many
# bytes and truncated beyond it.
MAX_RESPONSE_BYTES = 4_000_000
MAX_PAGE_CHARS = 20000

# Language codes become hostnames (``{lang}.wikipedia.org``), so
# they are validated strictly: anything else could inject a
# different host into the request URL.
_LANG_RE = re.compile(r"^[a-z]{2,3}(-[a-z]+)?$")


def _validate_lang(lang: str) -> str:
    if not _LANG_RE.match(lang or ""):
        raise ValueError(f"invalid language code: {lang!r}")
    return lang


def _validate_positive(name: str, value: float,
                       allow_zero: bool = False) -> float:
    value = float(value)
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _read_capped(resp, limit: int = MAX_RESPONSE_BYTES,
                 deadline: float | None = None) -> bytes:
    """Read at most ``limit`` bytes, in chunks, before ``deadline``.

    Chunked so a slow-drip response (each recv just under the
    socket timeout) cannot hold the caller past the total budget:
    the deadline is re-checked between chunks.  A single blocking
    ``read`` on a custom opener can still overrun it; the pinned
    production transport also sets the socket timeout to the
    remaining budget.
    """
    if not (0 < limit <= MAX_RESPONSE_BYTES):
        raise ValueError(
            f"read limit must be in (0, {MAX_RESPONSE_BYTES}], "
            f"got {limit}")
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("response read exceeded total budget")
        chunk = resp.read(min(65536, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


MAX_JSON_DEPTH = 64


def _json_depth_exceeded(text: str) -> bool:
    """String-aware bracket-depth scan (JSON bomb guard).

    ``json.loads`` on deeply nested input raises RecursionError
    (not ValueError) around depth ~10000, which escaped several
    ``except (OSError, ValueError)`` handlers; a 4 MB body can
    nest ~2M deep.  Reject beyond a generous depth first.
    """
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                return True
        elif ch in "]}":
            depth -= 1
    return False


def safe_json_loads(data: bytes | str):
    """json.loads with depth/size sanity for untrusted payloads.

    Raises ValueError on anything hostile or malformed; callers
    already degrade to "not learned" on ValueError.
    """
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    if len(text) > MAX_RESPONSE_BYTES or _json_depth_exceeded(text):
        raise ValueError("JSON payload too large or nested too deep")

    def _bounded_int(digits: str) -> int:
        if len(digits) > 100:
            raise ValueError("JSON integer literal too large")
        return int(digits)

    def _reject_constant(name: str):
        raise ValueError(f"non-standard JSON constant: {name}")

    return json.loads(text, parse_int=_bounded_int,
                      parse_constant=_reject_constant)


def _read_cache_file(cache_file: Path) -> bytes | None:
    """Read a cache file, refusing symlinks/non-regular files.

    Cache filenames are predictable (sha256 of the URL), so on a
    shared cache directory another local process could plant a
    symlink to a private file and have its contents parsed into
    the graph/UI.  Refuse anything that is not a plain file.
    """
    try:
        info = cache_file.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or cache_file.is_symlink():
        return None
    if info.st_size > MAX_RESPONSE_BYTES:
        return None
    try:
        with open(cache_file, "rb") as fh:
            data = fh.read(MAX_RESPONSE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= MAX_RESPONSE_BYTES else None


def _write_cache_file(cache_dir: Path, cache_file: Path,
                      data: bytes) -> None:
    """Atomically write a cache file without following symlinks.

    Writes to an unpredictable O_EXCL temp file (mode 0600) in a
    0700 directory, then os.replace()s over the target: replace
    swaps the directory entry itself, so a planted symlink at
    the target path is replaced, never written through (which
    would truncate whatever file it pointed at).
    """
    try:
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(cache_dir, 0o700)
        except OSError:
            pass  # Windows ACLs: chmod is best-effort there
        tmp = cache_dir / f".tmp-{secrets.token_hex(8)}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, cache_file)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    except OSError:
        pass  # cache is an optimization; never crash on it


_SENSITIVE_QUERY_PARAMS = frozenset({
    "key", "api_key", "apikey", "access_token", "token", "auth",
    "authorization", "password", "passwd", "secret", "session",
    "sessionid", "sid", "signature", "sig", "credential",
    "credentials", "private_key", "client_secret",
})


def _idna_host(host: str) -> str | None:
    """ASCII (punycode) form of a hostname, or None if invalid.

    Homograph hosts (Cyrillic lookalikes etc.) must display as
    xn--... in provenance, not as a visual copy of a real site,
    and identity comparison must use one canonical form.
    """
    host = host.rstrip(".").lower()
    if not host or len(host) > 253:
        return None
    try:
        ipaddress.ip_address(host)
        return host  # IP literal (v4 or v6) is already canonical
    except ValueError:
        pass
    labels = host.split(".")
    if any(not label or len(label) > 63 for label in labels):
        return None
    try:
        return host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return None


def canonical_source_identity(source: str) -> str:
    """Scheme-insensitive identity for a web source string.

    ``http://example.com/x`` and ``https://example.com/x`` are the
    same publisher, so for source-correlation purposes both map to
    ``web://example.com/x`` (credentials and fragment dropped).
    This is an identity key, not a fetch locator and not a claim
    that the page was fetched over TLS.  Non-web source strings
    (``sim://...``, local paths, bare labels) pass through.
    Applied at ingestion boundaries outside the frozen cycle,
    whose ``_origin`` key includes the scheme.
    """
    try:
        parsed = urllib.parse.urlparse(source)
        port = parsed.port
    except ValueError:
        return sanitize_field(source)[:500]
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return sanitize_field(source)[:500]
    host = _idna_host(parsed.hostname)
    if host is None:
        return sanitize_field(source)[:500]
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    identity = f"web://{netloc}{parsed.path or '/'}"
    # Provenance is shown in the UI and audit log: never carry
    # credentials or secret-looking query parameters into it.
    kept = [(k, v) for k, v in urllib.parse.parse_qsl(
                parsed.query, keep_blank_values=True)
            if k.lower() not in _SENSITIVE_QUERY_PARAMS]
    if kept:
        identity += "?" + urllib.parse.urlencode(kept)
    return sanitize_field(identity)[:2000]


def safe_source_url(source: str) -> str:
    """Display/provenance form of a fetched page's URL.

    Keeps the scheme (https vs http is real information) but
    drops userinfo, fragment, and secret-looking query
    parameters, and punycodes the host, so provenance shown in
    the UI/audit log can neither leak credentials nor visually
    spoof another site.  (Clustering identity is the separate
    scheme-insensitive ``canonical_source_identity``.)
    """
    identity = canonical_source_identity(source)
    if identity.startswith("web://"):
        scheme = urllib.parse.urlparse(source).scheme
        return scheme + identity[len("web"):]
    return identity


def canonical_page(page: Page) -> Page:
    """Sanitize an untrusted page at the ingestion boundary.

    Scheme-insensitive source identity (http/https copies of one
    publisher cluster as one source) and -- trust-boundary
    hardening -- removal of self-declared adjudication metadata:
    a fetched page must not be able to declare its own validity
    period / sense context (evading contradiction handling), a
    primary source, verification paths, falsifiability, or
    executable artifacts (primary text / verification cases /
    predictions it authored itself) and have the frozen cycle
    treat those declarations as evidence.  Real-web sources
    supply none of this metadata; experiments that need it call
    the frozen cycle directly with fixture pages, bypassing this
    boundary deliberately.  Citation/dependency edges are kept
    (they only ever *reduce* independence) but canonicalized.
    """
    from dataclasses import replace
    return replace(
        page,
        # Bound and de-weaponize the body before the frozen
        # extractor's regexes or the UI ever see it: page text
        # is attacker-controlled (control/bidi/zero-width
        # characters, unbounded length).
        text=sanitize_untrusted_text(
            str(page.text))[:MAX_PAGE_CHARS],
        source=canonical_source_identity(page.source),
        valid_from=None, valid_to=None, context="",
        cites=tuple(canonical_source_identity(c) for c in page.cites),
        depends_on=tuple(canonical_source_identity(d)
                         for d in page.depends_on),
        primary_source="", verification=(), falsifiable=False,
        primary_text="", verification_cases=(), predictions=())


def safe_found_by(found_by: str) -> str:
    """Contributor label for web-found (not human-taught) claims.

    The frozen adjudication treats contributor ``"human"`` as
    human-taught and outranking web claims.  A human merely
    *finding* a page must not confer that priority on whatever
    the page says, so ingestion boundaries relabel it.
    """
    return "human-found" if found_by == "human" else found_by


# ---------------------------------------------------------------------------
# SSRF guard for fetching untrusted URLs (search-result links).
#
# ``fetch_url_text`` follows links that come from search engines, so
# the target is attacker-influencable.  Policy:
#
# - http/https only, no embedded credentials, a real hostname;
# - ``localhost`` / ``*.localhost`` / ``*.local`` / ``*.internal``
#   names are refused outright;
# - IP literals and *every* DNS answer must be globally routable
#   (``ipaddress`` ``is_global``: excludes loopback, private,
#   link-local incl. cloud metadata 169.254.169.254, CGNAT,
#   multicast, reserved, unspecified);
# - the connection is pinned to a validated IP (TLS SNI and
#   certificate verification still use the original hostname), so
#   a DNS answer that changes between validation and connect
#   (rebinding / TOCTOU) cannot redirect the socket inward;
# - redirects are followed manually, at most ``MAX_REDIRECTS``
#   hops, and every hop goes through the same validation.
#
# Test seam: an injected ``opener`` replaces the transport, so DNS
# resolution/pinning is skipped for it (the caller owns the
# transport); scheme/host/IP-literal checks and redirect
# re-validation still apply.  The production path (no opener)
# always validates and pins.  ``resolver`` can be injected to
# unit-test the DNS policy without network access.
# ---------------------------------------------------------------------------

MAX_REDIRECTS = 5
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


_TRANSLATION_NETWORKS = tuple(
    ipaddress.ip_network(cidr) for cidr in (
        "64:ff9b::/96",      # NAT64 well-known prefix
        "64:ff9b:1::/48",    # NAT64 local-use prefix
        "::/96",             # IPv4-compatible (deprecated)
        "2001::/32",         # Teredo (embeds an IPv4 endpoint)
    ))


def _is_public_ip(text: str) -> bool:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    if not address.is_global:
        return False
    # ``is_global`` alone is not enough: NAT64/Teredo/compatible
    # addresses can embed a private or metadata IPv4 target
    # (e.g. 64:ff9b::a9fe:a9fe embeds 169.254.169.254 and
    # reports is_global=True), and a translation gateway could
    # deliver the connection there.  Refuse the whole prefixes.
    if isinstance(address, ipaddress.IPv6Address) and any(
            address in network for network in _TRANSLATION_NETWORKS):
        return False
    return True


def _default_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    seen: list[str] = []
    for info in infos:
        ip = info[4][0]
        if ip not in seen:
            seen.append(ip)
    return seen


def validate_public_url(
        url: str,
        resolver: Callable | None = None) -> tuple | None:
    """Validate an untrusted URL for fetching.

    Returns ``(parsed, port, ips)`` where ``ips`` is the validated
    list of globally routable addresses to connect to (empty when
    ``resolver`` is the explicit ``False`` test seam: structural
    checks only, no DNS), or ``None`` if the URL must not be
    fetched.
    """
    # Parser-differential guards: whitespace/control/backslash
    # in a URL are interpreted differently by different parsers
    # (browsers strip tabs/newlines and treat \\ as /), which
    # is exactly how SSRF allowlists get bypassed.  Refuse them
    # and absurd lengths outright instead of normalizing.
    if not isinstance(url, str) or len(url) > 8192 or any(
            ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\"
            for c in url):
        return None
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port  # raises on a malformed port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = parsed.hostname
    if not host or parsed.username or parsed.password:
        return None
    host = _idna_host(host)
    if host is None:
        return None
    # Non-canonical numeric host forms (2130706433, 0177.0.0.1,
    # 127.1, 0x7f000001) are parsed as IPs by inet_aton-style
    # resolvers but not by ipaddress; only canonical IP literals
    # (checked below) or real hostnames may pass.
    if re.fullmatch(r"[0-9.]+", host) or re.fullmatch(
            r"0[xX][0-9a-fA-F.]+", host):
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return None
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return None
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    elif not (1 <= port <= 65535):
        return None
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass  # a hostname: resolve below
    else:
        return (parsed, port, [host]) if _is_public_ip(host) else None
    if resolver is False:
        return parsed, port, []
    try:
        ips = list((resolver or _default_resolver)(host, port))
    except Exception:
        return None
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        return None
    return parsed, port, ips


def _tls_context() -> ssl.SSLContext:
    """Default TLS context with TLS 1.2 as the floor.

    ``create_default_context`` alone still permits TLSv1/1.1 on
    some builds (CodeQL ``py/insecure-protocol``); pin the minimum
    explicitly.  Certificate verification and hostname checking
    stay at the secure defaults.
    """
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


def _pinned_get(parsed, port: int, ips: list[str],
                timeout: float,
                deadline: float | None = None,
                extra_headers: dict | None = None
                ) -> tuple[int, dict, bytes]:
    """GET ``parsed`` connecting only to a pre-validated IP."""
    host = _idna_host(parsed.hostname) or parsed.hostname
    # Percent-encode anything non-ASCII/control in the request
    # target so it can never smuggle extra request lines/headers.
    path = urllib.parse.quote(
        parsed.path or "/",
        safe="/%:@!$&'()*+,;=~._-")
    if parsed.query:
        path += "?" + urllib.parse.quote(
            parsed.query, safe="=&%:@!$'()*+,;/?~._-")
    if deadline is None:
        deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    for ip in ips:
        conn = None
        sock = None
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("fetch exceeded total budget")
            sock = socket.create_connection(
                (ip, port), timeout=min(timeout, remaining))
            if parsed.scheme == "https":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("fetch exceeded total budget")
                sock.settimeout(min(timeout, remaining))
                sock = _tls_context().wrap_socket(
                    sock, server_hostname=host)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("fetch exceeded total budget")
            sock.settimeout(min(timeout, remaining))
            conn = http.client.HTTPConnection(
                host, port, timeout=min(timeout, remaining))
            conn.sock = sock
            headers = {
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "identity",
                "Connection": "close",
            }
            if extra_headers:
                headers.update(extra_headers)
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            body = _read_capped(resp, deadline=deadline)
            headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, headers, body
        except Exception as exc:  # try the next validated address
            last_error = exc
        finally:
            if conn is not None:
                conn.close()
            elif sock is not None:
                sock.close()
    raise last_error or OSError("no validated address reachable")


def _http_get(url: str, timeout: float = 15.0,
              opener: Callable | None = None,
              resolver: Callable | None = None,
              headers: dict | None = None) -> bytes | None:
    """GET an untrusted URL under the SSRF policy above.

    Returns the (size-capped) body on HTTP 200, else ``None``.
    Redirects are re-validated hop by hop.  ``timeout`` is the
    total budget for the whole redirect chain, not per hop, so a
    slow-drip or redirect-looping endpoint is bounded in time as
    well as bytes.
    """
    deadline = time.monotonic() + timeout
    for _hop in range(MAX_REDIRECTS + 1):
        if time.monotonic() >= deadline:
            return None
        validated = validate_public_url(
            url, resolver=False if opener is not None
            and resolver is None else resolver)
        if validated is None:
            return None
        parsed, port, ips = validated
        try:
            if opener is not None:
                request = urllib.request.Request(
                    url, headers={"User-Agent": USER_AGENT,
                                  **(headers or {})})
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                with opener(request, timeout=remaining) as resp:
                    status = getattr(resp, "status", None)
                    if status is None and hasattr(resp, "getcode"):
                        status = resp.getcode()
                    headers = getattr(resp, "headers", None)
                    location = (headers.get("Location")
                                if headers is not None else None)
                    body = _read_capped(resp, deadline=deadline)
                status = 200 if status is None else status
            else:
                status, resp_headers, body = _pinned_get(
                    parsed, port, ips, timeout, deadline=deadline,
                    extra_headers=headers)
                location = resp_headers.get("location")
        except Exception:
            return None
        if status in _REDIRECT_STATUSES and location:
            new_url = urllib.parse.urljoin(url, location)
            # Never forward credential headers to a different
            # host (or downgrade https -> http) via redirect.
            old = urllib.parse.urlparse(url)
            new = urllib.parse.urlparse(new_url)
            if headers and (new.hostname != old.hostname
                            or (old.scheme == "https"
                                and new.scheme != "https")):
                headers = None
            url = new_url
            continue
        return body if status == 200 else None
    return None  # redirect limit exceeded


# Bounded quantifiers throughout: unclosed markup in hostile
# text ("<script" repeated, "{{" without "}}") must not turn
# cleanup quadratic (measured: "<script" x20000 took 1.7 s and
# x40000 did not finish in 10 s with unbounded [^>]+ / .*?).
_WIKITEXT_PATTERNS = [
    (re.compile(r"\{\{[^{}]{0,2000}\}\}"), ""),   # templates
    (re.compile(r"\[\[(?:[^\]|]{0,500}\|)?([^\]]{1,500})\]\]"),
     r"\1"),                                        # [[a|b]] -> b
    (re.compile(r"\[(?:https?://\S{1,2000})\s+([^\]]{1,500})\]"),
     r"\1"),
    (re.compile(r"<ref[^>]{0,500}>[^<]{0,10000}</ref>"), ""),
    (re.compile(r"<[^>]{1,1000}>"), ""),
    (re.compile(r"^=+\s*(.{0,500}?)\s*=+$", re.M), r"\1"),
    (re.compile(r"'{2,}"), ""),                       # bold/italic
]

MAX_CLEAN_CHARS = 1_000_000


def clean_text(text: str) -> str:
    """Strip residual wikitext/HTML markup, leaving plain terms.

    Extracts are requested as plain text (explaintext), but residual
    markup still leaks through; graph triples must contain clean
    terms, never [[links]] or {{templates}}.
    """
    text = sanitize_untrusted_text(str(text))[:MAX_CLEAN_CHARS]
    for pattern, repl in _WIKITEXT_PATTERNS:
        text = pattern.sub(repl, text)
    # Unescape can reintroduce entities for control/bidi chars
    # (&#x202e;), so sanitize again on the way out.
    return sanitize_untrusted_text(html_lib.unescape(text))


def default_cache_dir() -> Path:
    base = os.environ.get(
        "FIRE_OCEAN_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "fire-ocean"))
    return Path(base)


class _ApiSource:
    """Shared cached/rate-limited JSON API plumbing.

    Used by the Wikipedia/Wikidata/Wiktionary sources.  Responses
    are size-capped (``MAX_RESPONSE_BYTES``); any network or parse
    failure returns ``None`` so callers degrade to "not learned"
    instead of crashing.
    """

    def __init__(self, host: str, cache_name: str,
                 cache_dir: Path | None = None,
                 min_interval: float = 1.0, timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        self.host = host
        self.cache_dir = (cache_dir if cache_dir is not None
                          else default_cache_dir() / cache_name)
        self.min_interval = _validate_positive(
            "min_interval", min_interval, allow_zero=True)
        self.timeout = _validate_positive("timeout", timeout)
        self._opener = opener
        self._last_request = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    def _api(self, params: dict) -> dict | None:
        params = {**params, "format": "json"}
        url = (f"https://{self.host}/w/api.php?"
               + urllib.parse.urlencode(params))
        cache_file = self.cache_dir / (
            hashlib.sha256(url.encode()).hexdigest() + ".json")
        cached = _read_cache_file(cache_file)
        if cached is not None:
            self.cache_hits += 1
            try:
                payload = safe_json_loads(cached)
                return payload if isinstance(payload, dict) else None
            except ValueError:
                pass  # corrupt/oversized cache: refetch
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        try:
            self._last_request = time.monotonic()
            self.requests_made += 1
            body = _http_get(url, timeout=self.timeout,
                             opener=self._opener)
            if body is None:
                return None
            payload = safe_json_loads(body)
            if not isinstance(payload, dict):
                return None
        except Exception:
            return None  # offline / API error: graceful, no crash
        _write_cache_file(
            self.cache_dir, cache_file,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        return payload


class WikipediaSource(_ApiSource):
    """Wikipedia API source with caching and rate-limit respect."""

    def __init__(self, lang: str = "ja", cache_dir: Path | None = None,
                 min_interval: float = 1.0, max_results: int = 3,
                 timeout: float = 15.0,
                 opener: Callable | None = None) -> None:
        self.lang = _validate_lang(lang)
        super().__init__(f"{self.lang}.wikipedia.org", "wikipedia",
                         cache_dir=cache_dir,
                         min_interval=min_interval, timeout=timeout,
                         opener=opener)
        if int(max_results) < 1:
            raise ValueError("max_results must be >= 1")
        self.max_results = min(int(max_results), 50)

    # -- source interface --------------------------------------------------
    def __call__(self, term: str) -> list[Page]:
        search = self._api({
            "action": "query", "list": "search", "srsearch": term,
            "srlimit": str(self.max_results),
        })
        if not search:
            return []
        titles = [sanitize_field(hit["title"])[:500] for hit in
                  search.get("query", {}).get("search", [])
                  if isinstance(hit, dict)
                  and isinstance(hit.get("title"), str)
                  and hit["title"].strip()][:self.max_results]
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
        raw_pages = extracts.get("query", {}).get("pages", {})
        if not isinstance(raw_pages, dict):
            return []
        for page in list(raw_pages.values())[:self.max_results]:
            if not isinstance(page, dict):
                continue
            extract = page.get("extract")
            text = extract.strip() if isinstance(extract, str) else ""
            if text:
                title = page.get("title", term)
                if not isinstance(title, str):
                    title = term
                pages.append(Page(
                    f"https://{self.lang}.wikipedia.org/wiki/"
                    f"{urllib.parse.quote(title)}",
                    clean_text(text)[:MAX_PAGE_CHARS]))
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
        members = payload.get("query", {}).get(
            "categorymembers", [])
        if not isinstance(members, list):
            return []
        return [sanitize_field(m["title"])[:500] for m in members
                if isinstance(m, dict)
                and isinstance(m.get("title"), str)
                and m["title"].strip()][:500]


class LocalCorpusSource:
    """Streaming local corpus: directory of .txt, or JSONL {title, text}.

    Only a title index is held in memory; document texts are read on
    demand, so corpora far larger than RAM can be ingested term by term.
    """

    MAX_FILES = 100_000
    MAX_TITLE_CHARS = 500

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._files: dict[str, Path] = {}
        self._offsets: dict[str, int] = {}
        if self.path.is_dir():
            root = self.path.resolve()
            scanned = 0
            for file in sorted(self.path.rglob("*.txt")):
                scanned += 1
                if scanned > self.MAX_FILES:
                    break
                # A corpus directory is untrusted content too: a
                # symlinked .txt must not pull files from outside
                # the corpus root into the graph/UI.
                try:
                    resolved = file.resolve()
                    if not resolved.is_relative_to(root) \
                            or not resolved.is_file():
                        continue
                except OSError:
                    continue
                title = sanitize_field(file.stem)
                if title and len(title) <= self.MAX_TITLE_CHARS:
                    self._files.setdefault(title, resolved)
        elif self.path.suffix == ".jsonl":
            with open(self.path, "rb") as fh:
                while True:
                    offset = fh.tell()
                    # Cap each line: one hostile/huge record must
                    # not be loaded whole just to index its title.
                    line = fh.readline(MAX_RESPONSE_BYTES + 1)
                    if not line:
                        break
                    if len(line) > MAX_RESPONSE_BYTES:
                        # Skip the rest of the oversized line.
                        while not line.endswith(b"\n"):
                            line = fh.readline(MAX_RESPONSE_BYTES)
                            if not line:
                                break
                        continue
                    try:
                        record = safe_json_loads(line)
                        title = record["title"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    # Hostile records: title must be a short
                    # string (a list title crashed indexing with
                    # unhashable-type; a huge title bloats it).
                    if not isinstance(title, str):
                        continue
                    title = sanitize_field(title)
                    if not title or len(title) > self.MAX_TITLE_CHARS:
                        continue
                    if len(self._offsets) >= self.MAX_FILES:
                        break
                    self._offsets.setdefault(title, offset)
        elif not self.path.exists():
            raise FileNotFoundError(
                f"LocalCorpusSource path does not exist: {self.path}")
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
                with open(self._files[term], "rb") as fh:
                    # Only MAX_PAGE_CHARS survive anyway; read a
                    # bounded prefix (4 bytes/char worst case).
                    text = fh.read(MAX_PAGE_CHARS * 4).decode(
                        "utf-8", errors="ignore")
            except OSError:
                return []
            return [Page(str(self._files[term]),
                         sanitize_untrusted_text(text)
                         [:MAX_PAGE_CHARS])]
        if term in self._offsets:
            try:
                with open(self.path, "rb") as fh:
                    fh.seek(self._offsets[term])
                    record = safe_json_loads(
                        fh.readline(MAX_RESPONSE_BYTES + 1))
            except (OSError, ValueError):
                return []
            raw_text = record.get("text", "") \
                if isinstance(record, dict) else ""
            text = clean_text(
                raw_text if isinstance(raw_text, str) else ""
            )[:MAX_PAGE_CHARS]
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


MAX_BULK_INGEST_TERMS = 100_000


def bulk_ingest(cycle: KnowledgeCycle, terms: Iterable[str],
                found_by: str = "agent",
                correct_each: bool = False,
                max_terms: int = MAX_BULK_INGEST_TERMS
                ) -> IngestReport:
    """Run the Stage 7 learning step over many seed terms.

    Contradiction correction runs once at the end by default (it is
    O(graph)); pass ``correct_each=True`` for small term lists where
    immediate correction matters more than throughput.
    """
    report = IngestReport()
    start = time.monotonic()
    # Ingestion boundary (outside the frozen cycle): canonicalize
    # source identities scheme-insensitively so http/https copies
    # of one publisher cluster as one source, and never let a
    # web-found claim carry the human-taught contributor label.
    original_source = cycle.source

    def canonical_source(term: str):
        return [canonical_page(p) if isinstance(p, Page) else p
                for p in original_source(term)]

    cycle.source = canonical_source
    try:
        from itertools import islice
        for term in islice(terms, max(0, int(max_terms))):
            if not isinstance(term, str) or not term.strip() \
                    or len(term) > 500:
                continue
            term = sanitize_field(term)
            learned = cycle.learn_term(
                term, found_by=safe_found_by(found_by))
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
    finally:
        cycle.source = original_source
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


class WikidataSource(_ApiSource):
    """Structured relations from Wikidata, normalized to graph vocabulary.

    Emits definitional sentences in the graph's own relation words
    (is_a/used_for/related_to) so the same extractor consumes them;
    the source recorded in provenance is wikidata.org, keeping
    source monoculture visible.
    """

    def __init__(self, lang: str = "ja", **kw) -> None:
        super().__init__("www.wikidata.org", "wikidata", **kw)
        self.lang = _validate_lang(lang)

    def __call__(self, term: str) -> list[Page]:
        search = self._api({
            "action": "wbsearchentities", "search": term,
            "language": self.lang, "limit": "1",
        })
        hits = (search or {}).get("search", [])
        if not isinstance(hits, list) or not hits \
                or not isinstance(hits[0], dict):
            return []
        qid = hits[0].get("id")
        # QID goes into URLs and provenance; only the canonical
        # form may pass (a hostile/compromised endpoint must not
        # inject path segments or lookalike identifiers).
        if not isinstance(qid, str) \
                or not re.fullmatch(r"Q[1-9][0-9]{0,15}", qid):
            return []
        entity = self._api({
            "action": "wbgetentities", "ids": qid,
            "props": "claims|labels", "languages": f"{self.lang}|en",
        })
        entities = (entity or {}).get("entities", {})
        if not isinstance(entities, dict):
            return []
        claims = entities.get(qid, {}).get("claims", {}) \
            if isinstance(entities.get(qid), dict) else {}
        if not isinstance(claims, dict):
            return []
        wanted: list[tuple[str, str]] = []  # (relation, value qid)
        for prop, relation in WIKIDATA_RELATIONS.items():
            prop_claims = claims.get(prop, [])
            if not isinstance(prop_claims, list):
                continue
            for claim in prop_claims[:3]:
                if not isinstance(claim, dict):
                    continue
                snak = claim.get("mainsnak", {})
                datavalue = snak.get("datavalue", {}) \
                    if isinstance(snak, dict) else {}
                value = datavalue.get("value", {}) \
                    if isinstance(datavalue, dict) else {}
                if isinstance(value, dict) and isinstance(
                        value.get("id"), str) and re.fullmatch(
                        r"Q[1-9][0-9]{0,15}", value["id"]):
                    wanted.append((relation, value["id"]))
        if not wanted:
            return []
        labels_payload = self._api({
            "action": "wbgetentities",
            "ids": "|".join(sorted({q for _, q in wanted})),
            "props": "labels", "languages": f"{self.lang}|en",
        })
        label_entities = (labels_payload or {}).get("entities", {})
        if not isinstance(label_entities, dict):
            return []
        sentences = []
        for relation, value_qid in wanted:
            ent = label_entities.get(value_qid, {})
            labels = ent.get("labels", {}) \
                if isinstance(ent, dict) else {}
            if not isinstance(labels, dict):
                continue
            label = None
            for lang in (self.lang, "en"):
                entry = labels.get(lang)
                if isinstance(entry, dict) and isinstance(
                        entry.get("value"), str):
                    label = entry["value"]
                    break
            if label:
                sentences.append(_RELATION_SENTENCE[relation].format(
                    s=sanitize_field(term)[:500],
                    o=sanitize_field(clean_text(label))[:500]))
        if not sentences:
            return []
        return [Page(f"https://www.wikidata.org/wiki/{qid}",
                     "".join(sentences))]


class WiktionarySource(_ApiSource):
    """Definitions from Wiktionary (plain-text extracts, cleaned)."""

    def __init__(self, lang: str = "ja", **kw) -> None:
        lang = _validate_lang(lang)
        super().__init__(f"{lang}.wiktionary.org", "wiktionary", **kw)
        self.lang = lang

    def __call__(self, term: str) -> list[Page]:
        payload = self._api({
            "action": "query", "prop": "extracts", "explaintext": "1",
            "exlimit": "max", "titles": term,
        })
        pages = []
        raw_pages = (payload or {}).get("query", {}).get("pages", {})
        if not isinstance(raw_pages, dict):
            return []
        for page in list(raw_pages.values())[:50]:
            if not isinstance(page, dict):
                continue
            extract = page.get("extract")
            text = clean_text(extract.strip()) \
                if isinstance(extract, str) else ""
            if text:
                pages.append(Page(
                    f"https://{self.lang}.wiktionary.org/wiki/"
                    f"{urllib.parse.quote(term)}", text[:MAX_PAGE_CHARS]))
        return pages


def _strip_script_style(raw: str) -> str:
    """Remove <script>/<style> blocks in linear time.

    The regex form (``<(script|style)[^>]*>.*?</\\1>``) is
    quadratic on unclosed tags in hostile pages; this scanner
    only moves forward.  An unclosed block drops the rest of
    the document, which is the safe direction for extraction.
    """
    lowered = raw.lower()
    out: list[str] = []
    pos = 0
    while pos < len(raw):
        starts = [i for i in (lowered.find("<script", pos),
                              lowered.find("<style", pos))
                  if i != -1]
        if not starts:
            out.append(raw[pos:])
            break
        start = min(starts)
        tag = "script" if lowered.startswith("<script", start) \
            else "style"
        out.append(raw[pos:start])
        out.append(" ")
        close = lowered.find(f"</{tag}>", start)
        if close == -1:
            break
        pos = close + len(tag) + 3
    return "".join(out)


def fetch_url_text(url: str, timeout: float = 15.0,
                   opener: Callable | None = None,
                   resolver: Callable | None = None) -> Page | None:
    """Generic web page -> readable plain text (tags/scripts stripped).

    Result links come from search engines and are not trusted, so
    fetching goes through the SSRF guard above: http/https only
    (``file://`` must never reach the transport), every DNS answer
    globally routable, connection pinned to a validated IP, and
    redirects re-validated hop by hop.
    """
    body = _http_get(url, timeout=timeout, opener=opener,
                     resolver=resolver)
    if body is None:
        return None
    raw = body.decode("utf-8", errors="ignore")
    raw = _strip_script_style(raw)
    text = clean_text(re.sub(r"<[^>]{1,1000}>", "\n", raw))
    text = "\n".join(line.strip() for line in text.splitlines()
                     if line.strip())
    return Page(safe_source_url(url),
                text[:MAX_PAGE_CHARS]) if text else None


def wikipedia_source(term: str, lang: str = "ja",
                     timeout: float = 10.0) -> list[Page]:
    """Safe replacement for the frozen ``web_cycle.wikipedia_source``.

    The frozen original interpolates ``lang`` into the hostname
    unvalidated (host injection: ``lang="evil.example#"``) and
    reads the response uncapped.  This wrapper validates the
    language code, fetches through the SSRF-guarded capped
    transport, and is what the package exports; the frozen
    function remains reachable only by importing it directly
    from ``web_cycle`` (documented residual, unfreeze to remove).
    """
    try:
        lang = _validate_lang(lang)
    except ValueError:
        return []
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "exintro": "1", "format": "json", "titles": term,
    })
    body = _http_get(
        f"https://{lang}.wikipedia.org/w/api.php?{query}",
        timeout=timeout)
    if body is None:
        return []
    try:
        payload = safe_json_loads(body)
        pages = payload["query"]["pages"].values()
        return [Page(f"https://{lang}.wikipedia.org/wiki/"
                     f"{urllib.parse.quote(term)}",
                     sanitize_untrusted_text(page["extract"])
                     [:MAX_PAGE_CHARS])
                for page in list(pages)[:50]
                if isinstance(page, dict)
                and isinstance(page.get("extract"), str)
                and page["extract"]]
    except Exception:
        return []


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

    MAX_PAGES = 50

    def __call__(self, term: str) -> list[Page]:
        pages: list[Page] = []
        for _name, source in self.sources:
            if len(pages) >= self.MAX_PAGES:
                break
            try:
                # Bound each sub-source too: one source returning
                # an unbounded list must not exhaust memory here.
                for page in source(term):
                    pages.append(page)
                    if len(pages) >= self.MAX_PAGES:
                        break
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
        if int(max_results) < 1:
            raise ValueError("max_results must be >= 1")
        self.max_results = min(int(max_results), 50)
        self.fetch_pages = fetch_pages
        self.timeout = _validate_positive("timeout", timeout)
        self._opener = opener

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
        # API key in a header, never in the URL: URLs end up in
        # logs, caches, provenance, and redirect targets.
        query = urllib.parse.urlencode({
            "cx": self.cx, "q": term,
            "num": str(min(self.max_results, 10)),
        })
        url = f"https://www.googleapis.com/customsearch/v1?{query}"
        try:
            body = _http_get(
                url, timeout=self.timeout, opener=self._opener,
                headers={"X-Goog-Api-Key": self.api_key})
            if body is None:
                return []
            payload = safe_json_loads(body)
            if not isinstance(payload, dict):
                return []
        except Exception:
            return []
        pages = []
        items = payload.get("items", [])
        if not isinstance(items, list):
            return []
        for item in items[:self.max_results]:
            if not isinstance(item, dict):
                continue
            link = item.get("link", "")
            if not isinstance(link, str) or len(link) > 8192:
                continue
            title = item.get("title", "")
            snippet_text = item.get("snippet", "")
            snippet = clean_text(
                f"{title if isinstance(title, str) else ''}。"
                f"{snippet_text if isinstance(snippet_text, str) else ''}"
            )[:MAX_PAGE_CHARS]
            if self.fetch_pages and link:
                fetched = fetch_url_text(link, timeout=self.timeout,
                                         opener=self._opener)
                if fetched is not None:
                    pages.append(fetched)
                    continue
            if link and snippet:
                pages.append(Page(safe_source_url(link),
                                  snippet))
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
        self.min_interval = _validate_positive(
            "min_interval", min_interval, allow_zero=True)
        if int(max_results) < 1:
            raise ValueError("max_results must be >= 1")
        self.max_results = min(int(max_results), 50)
        self.fetch_pages = fetch_pages
        self.timeout = _validate_positive("timeout", timeout)
        self._opener = opener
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
        cached = _read_cache_file(cache_file)
        if cached is not None:
            self.cache_hits += 1
            raw = cached.decode("utf-8", errors="ignore")
        else:
            wait = self.min_interval - (time.monotonic()
                                        - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last_request = time.monotonic()
                self.requests_made += 1
                body = _http_get(url, timeout=self.timeout,
                                 opener=self._opener)
                if body is None:
                    return []
                raw = body.decode("utf-8", errors="ignore")
            except Exception:
                return []
            _write_cache_file(self.cache_dir, cache_file,
                              raw.encode("utf-8"))
        pages = []
        if "result-link" not in raw:
            return []  # anomaly/block page or no results
        for match in re.finditer(
                r"href=['\"]([^'\"]{1,2000})['\"]\s+"
                r"class=['\"]result-link['\"]"
                r"[^>]{0,500}>(.{0,2000}?)</a>.{0,5000}?"
                r"class=['\"]result-snippet['\"]"
                r"[^>]{0,500}>(.{0,5000}?)</td>",
                raw, flags=re.S):
            href = html_lib.unescape(match.group(1))
            # DDG wraps targets in a redirect: //duckduckgo.com/l/?uddg=
            parsed = urllib.parse.urlparse(
                "https:" + href if href.startswith("//") else href)
            target = urllib.parse.parse_qs(
                parsed.query).get("uddg", [href])[0]
            title = clean_text(re.sub(r"<[^>]{1,1000}>", "", match.group(2)))
            snippet = clean_text(re.sub(r"<[^>]{1,1000}>", "", match.group(3)))
            if self.fetch_pages and target.startswith("http"):
                fetched = fetch_url_text(target, timeout=self.timeout,
                                         opener=self._opener)
                if fetched is not None:
                    pages.append(fetched)
                    continue
            if target and snippet and target.startswith(
                    ("http://", "https://")):
                pages.append(Page(safe_source_url(target),
                                  f"{title}。{snippet}"
                                  [:MAX_PAGE_CHARS]))
            if len(pages) >= self.max_results:
                break
        return pages

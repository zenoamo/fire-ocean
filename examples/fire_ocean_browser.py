"""Fire Ocean Browser UI: human and Fire Ocean search together.

Run: python examples/fire_ocean_browser.py [--port 8765] [--fixture]

Dependency-free stdlib http.server UI over BrowserSession.  By
default searches hit the real Japanese Wikipedia API (massive
information or it is meaningless); --fixture forces the simulated
corpus, clearly labeled, for offline demos.  If the real source
returns nothing and the fixture knows the term, the fallback is
labeled in the history and audit log.
"""

import argparse
import html
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.browser import (BrowserSession, csrf_token_valid,
                                host_allowed, make_csrf_token,
                                origin_allowed)
from fire_ocean.web_cycle import simulated_web_source

SESSION: BrowserSession | None = None
LAST_RESULTS: list = []
# Per-process CSRF token: embedded in every POST form, verified
# before any state change.  Together with the Host allowlist and
# Origin check below, this stops other websites the user visits
# from driving this loopback UI (CSRF / DNS rebinding).
CSRF_TOKEN = make_csrf_token()
MAX_BODY_BYTES = 64 * 1024


def _csrf_field() -> str:
    return (f"<input type='hidden' name='csrf_token' "
            f"value='{CSRF_TOKEN}'>")


def render() -> bytes:
    state = SESSION.state()
    esc = html.escape
    history = "".join(
        f"<li>[{esc(h['who'])}] {esc(h['query'])} "
        f"({h['n_results']} results, {esc(h['source_label'])})</li>"
        for h in state["history"])
    results = "".join(
        f"<li><b>{esc(p.source)}</b><br>{esc(p.text[:500])}</li>"
        for p in LAST_RESULTS)
    triples = "".join(
        f"<li>{esc(t['subject'])} -[{esc(t['relation'])}]-&gt; "
        f"{esc(t['obj'])} (conf {t['confidence']:.2f}, "
        f"found by {esc(', '.join(t['found_by']) or 'seed')}) "
        f"<form method='post' action='/wrong' style='display:inline'>"
        f"{_csrf_field()}"
        f"<input type='hidden' name='s' value='{esc(t['subject'])}'>"
        f"<input type='hidden' name='r' value='{esc(t['relation'])}'>"
        f"<input type='hidden' name='o' value='{esc(t['obj'])}'>"
        f"<button>wrong</button></form></li>"
        for t in state["triples"])
    audit = "".join(
        f"<li>[{esc(e['step'])}] {esc(e['detail'])}</li>"
        for e in state["audit_log"])
    page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<title>Fire Ocean Browser</title></head><body>
<h1>Fire Ocean Browser</h1>
<p>Search source: <b>{esc(state['source_label'])}</b></p>
<p>Available sources: {esc(', '.join(
    a['label'] for a in state['available_sources']))}</p>
<h2>Search (human)</h2>
<form method="post" action="/search">
<input type="hidden" name="csrf_token" value="{CSRF_TOKEN}">
<input name="q" size="40" maxlength="500" placeholder="用語">
<button name="action" value="search">search</button>
<button name="action" value="learn">search + add to graph</button>
</form>
<h2>Agent encounter</h2>
<form method="post" action="/encounter">
<input type="hidden" name="csrf_token" value="{CSRF_TOKEN}">
<input name="text" size="60" maxlength="20000" placeholder="未知の用語を含む文">
<button>agent reads &amp; looks up unknowns</button>
</form>
<h2>Teach / confirm (human)</h2>
<form method="post" action="/teach">
<input type="hidden" name="csrf_token" value="{CSRF_TOKEN}">
<input name="s" maxlength="500" placeholder="subject">
<input name="r" maxlength="500" placeholder="relation">
<input name="o" maxlength="500" placeholder="object">
<button>teach</button>
</form>
<h2>Last results</h2><ul>{results}</ul>
<h2>Search history (shared)</h2><ul>{history}</ul>
<h2>Graph triples</h2><ul>{triples}</ul>
<h2>Audit log</h2><ul>{audit}</ul>
</body></html>"""
    return page.encode("utf-8")


# Defense in depth on top of html.escape everywhere: even if a
# future template bug let markup through, CSP forbids scripts,
# framing, and form posts to anywhere but this origin.
CSP = ("default-src 'none'; style-src 'unsafe-inline'; "
       "form-action 'self'; base-uri 'none'; "
       "frame-ancestors 'none'")


class Handler(BaseHTTPRequestHandler):
    # Bound slow-loris style stalls on the single-threaded server.
    timeout = 30
    # Do not advertise Python/http.server versions.
    server_version = "FireOceanBrowser"
    sys_version = ""

    def _security_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
    def _reject(self, status: int, message: str):
        body = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not host_allowed(self.headers.get("Host")):
            return self._reject(403, "forbidden host")
        # Only the root page exists; do not hand the CSRF token
        # out on arbitrary paths.
        if self.path.split("?", 1)[0] != "/":
            return self._reject(404, "not found")
        body = render()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global LAST_RESULTS
        host = self.headers.get("Host")
        if not host_allowed(host):
            return self._reject(403, "forbidden host")
        if not origin_allowed(self.headers.get("Origin"), host):
            return self._reject(403, "forbidden origin")
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._reject(400, "bad content-length")
        if length < 0 or length > MAX_BODY_BYTES:
            return self._reject(413, "request body too large")
        if self.path not in ("/search", "/encounter", "/teach",
                             "/wrong"):
            return self._reject(404, "not found")
        content_type = (self.headers.get("Content-Type") or "")
        if not content_type.startswith(
                "application/x-www-form-urlencoded"):
            return self._reject(415, "unsupported content type")
        try:
            form = parse_qs(
                self.rfile.read(length).decode(
                    "utf-8", errors="ignore"),
                max_num_fields=16)
        except ValueError:
            return self._reject(400, "too many form fields")
        get = lambda k: form.get(k, [""])[0].strip()
        if not csrf_token_valid(CSRF_TOKEN, get("csrf_token")):
            return self._reject(403, "bad csrf token")
        try:
            self._dispatch(get)
        except ValueError:
            return self._reject(400, "input too large")
        self.send_response(303)
        self.send_header("Location", "/")
        self._security_headers()
        self.end_headers()

    def _dispatch(self, get):
        global LAST_RESULTS
        if self.path == "/search" and get("q"):
            if get("action") == "learn":
                SESSION.human_learn(get("q"))
            LAST_RESULTS = SESSION.history[-1].results \
                if SESSION.history else []
            if get("action") != "learn":
                LAST_RESULTS = SESSION.human_search(get("q")).results
        elif self.path == "/encounter" and get("text"):
            SESSION.agent_encounter(get("text"))
            LAST_RESULTS = (SESSION.history[-1].results
                            if SESSION.history else [])
        elif self.path == "/teach" and get("s") and get("r") and get("o"):
            SESSION.human_teach(get("s"), get("r"), get("o"))
        elif self.path == "/wrong" and get("s"):
            SESSION.human_mark_wrong(get("s"), get("r"), get("o"))

    def log_message(self, *args):
        pass


def main():
    global SESSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765,
                        help="loopback port (1024-65535)")
    parser.add_argument("--fixture", action="store_true",
                        help="use simulated corpus (offline demo only)")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be in 1024-65535 "
                     "(the UI always binds 127.0.0.1 only)")
    if args.fixture:
        SESSION = BrowserSession(
            source=simulated_web_source,
            source_label="simulated fixture [offline demo]",
            allow_fixture_fallback=False)
    else:
        SESSION = BrowserSession()  # real Wikipedia by default
    print(f"Fire Ocean Browser: http://127.0.0.1:{args.port}/ "
          f"(source: {SESSION.source_label})")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

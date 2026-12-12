# Security Policy

Fire Ocean is a personal research prototype. It fetches untrusted
web content and runs a loopback-only local UI, so it is hardened
as if every fetched page, search result, corpus file, and UI
input were attacker-controlled (see "Security notes" in the
README for the detailed disposition of past scanner alerts).

## Supported versions

Only the latest `main` is supported. There are no releases and
no backports.

## Reporting a vulnerability

Please report privately via GitHub Security Advisories
("Report a vulnerability" under the repository's Security tab)
rather than a public issue, especially for anything that could
affect a user's PC (code execution, SSRF to local services,
credential leakage, UI compromise). Include the affected file,
a minimal reproduction, and the impact you observed.

## Security model in one paragraph

Fetched content is evidence to be checked, never authenticated
data and never code: there is no `eval`/`exec`/`subprocess`/
`pickle` anywhere in the package, no XML parsing, and JSON is
parsed with depth/size limits. Outbound fetching goes through an
SSRF guard (public IPs only, pinned connections, re-validated
redirects, TLS >= 1.2). The Browser UI binds `127.0.0.1` only
and requires a per-process CSRF token plus Host/Origin checks.
API keys come from environment variables only and are sent in
headers, never URLs. Caches live outside the repository in a
private directory, are written atomically without following
symlinks, and are never committed.

## Known residuals

- The frozen evaluation files (`web_cycle.py` and friends) keep
  a few direct-call paths that bypass the ingestion-boundary
  hardening; they are documented in the README and require the
  evaluation-unfreeze procedure to change.
- This is not a sandbox: running the code runs Python with your
  user's privileges. See `docs/pc-security-checklist.md` for
  running it safely on a personal PC.

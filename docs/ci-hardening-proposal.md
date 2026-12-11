# CI hardening proposal (not yet applied)

The workflow files under `.github/workflows/` cannot be pushed
through the current GitHub App integration (no `workflows`
permission), so these changes are recorded here to apply via the
Web UI or a credential with workflow scope. Nothing in this
file is in effect until the workflows themselves change.

## ci.yml

- Add least-privilege permissions at the top level:
  `permissions: contents: read` (currently unset, so the
  default token permissions apply).
- `actions/checkout` with `persist-credentials: false` (the
  test job never pushes; a compromised test/dependency must not
  find a usable token in `.git/config`).
- Install from the project metadata instead of unpinned names:
  `python -m pip install -e ".[dev]"` so CI tests the same
  bounded ranges (`numpy>=1.24,<3`, `pytest>=7,<10`) users get,
  and drop the unconditional `pip install --upgrade pip`.
- Add `timeout-minutes: 15` to the job and a `concurrency`
  group that cancels superseded runs on the same ref.
- Pin third-party actions to full commit SHAs (with the version
  in a comment) once Dependabot is watching them; tags are
  mutable and a re-pointed tag is a supply-chain hole. Do not
  invent SHAs here -- copy them from each action's release page
  at apply time.

## codeql.yml

- Already least-privilege (`contents: read` top level,
  `security-events: write` only on the analyze job). Apply the
  same `persist-credentials: false`, SHA pinning, and
  `timeout-minutes` as above.

## Repository settings (Web UI only)

- Enable Dependabot alerts + security updates, secret scanning
  with push protection, and private vulnerability reporting
  (see SECURITY.md).
- Require status checks (CI + CodeQL) before merging to `main`,
  and block force-pushes to `main`.

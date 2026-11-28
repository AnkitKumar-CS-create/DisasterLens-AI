# Development progress

Branch `portfolio-customization`. The original MIT license and existing Git
history were preserved. All development remains local.

| Phase | Completed work | Verification or remaining dependency |
| --- | --- | --- |
| 1. Reliability | Default smoke discovery, targeted real-asset fixtures, branding assertions, missing-model 503 coverage, upload limits, and offloaded inference | Default pytest suite executes without imagery or weights. Local Python 3.14.0 verified; Python 3.12 remains the CI and Docker target. |
| 2. Database | PostgreSQL history, SQLAlchemy models, Alembic migration, immutable snapshots, cursor pages and report retrieval | Tested against a disposable PostgreSQL 15 cluster. Default tests use migrated temporary SQLite. |
| 3. Dashboard | History, paging, saved details, recovery states, and server-owned export | Headless Chrome verified missing-model behavior and the deterministic submit, refresh and reopen workflow. |
| 4. AI integration | Restricted checkpoint loading, SHA-256 provenance, calibration binding, and authorized training guide | Public upstream repository and Releases inspection found no compatible pair. No authorized xBD dataset or trained checkpoints were available locally. Real training and inference remain blocked. |
| 5. Deployment | Non-root Docker image, PostgreSQL Compose service, migration job, health endpoints, and CI workflows | YAML parsed locally, migrations verified against PostgreSQL. Docker and the hosted CI runner were unavailable in this session, so Compose execution remains unverified. |
| 6. Portfolio | README and screenshot, engineering and deployment references, interview questions and resume bullets | Screenshot captured from the actual no-checkpoint dashboard. Resume language describes verified work and distinguishes configured infrastructure. |

## Verification record

Run `.venv/bin/python -m pytest -ra` for the default suite. For PostgreSQL
verification, set `DISASTERLENS_TEST_DATABASE_URL` to a disposable database.
Tests apply and downgrade migrations. JavaScript is validated with
`node --check` and tested locally in headless Chrome.

| Check | Result |
| --- | --- |
| Python 3.14.0, default suite | 140 passed, 0 failed, 19 skipped for unavailable real checkpoints |
| Python 3.14.0, PostgreSQL 15 integration enabled | 140 passed, 0 failed, 19 skipped for unavailable real checkpoints |
| Browser | Desktop and 390 px layouts checked. Test pipeline supported upload, reload, detail rendering and stored PDF retrieval. |
| Static checks | JavaScript syntax, dependency consistency, Docker/CI YAML parsing and `git diff --check` passed. |

## Remaining work

- Provision authorized xBD imagery and compatible checkpoints or train both
  stages. Recompute calibration and log measured results against those
  exact artifacts. Run the real-model integration tests.
- Execute the Compose and hosted CI jobs and verify persistence across
  container recreation. No remote push or public deployment was performed.
- Before accepting outside imagery, define ownership, retention and backup
  policies, and add the relevant ingress limits and access controls.

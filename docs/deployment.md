# Deployment and operations

## Local Compose

Use Docker with the Compose plugin. Copy `.env.example` to `.env` and
replace both values. Use a long alphanumeric database password so it can
be embedded safely in the generated SQLAlchemy URL. Keep `.env` private.

```bash
cp .env.example .env
# Edit .env before continuing.
docker compose config --quiet
docker compose up --build
```

The API binds to `127.0.0.1:8000`. PostgreSQL is reachable only on the
Compose network. The migration service waits for PostgreSQL and applies
the schema before the API starts. The API runs as a non-root user, so
check read permissions on mounted checkpoint files.

| Check | Expected outcome |
| --- | --- |
| `GET /livez` | 200 when the app serves requests |
| `GET /readyz` with no checkpoints | 503 with `models_unavailable` |
| `GET /api/v1/analyses` with the configured key | 200 after migrations, even when the models are missing |
| `POST /api/v1/analyses` | 201 with a Location header when the database and both models are ready |

`docker compose down` stops the services while keeping the named database
volume. Removing the volume deletes stored analyses and images. Back up
PostgreSQL before upgrades and verify that a restore can reopen a stored
analysis. Ensure backup access follows the same policies as the live imagery.

## Model and migration operations

Mount `checkpoints/` read-only with `stage1/best.pt`, `stage2/best.pt`,
and optional `calibration.json`. Restart the API after changing the artifacts.
Check logs for startup errors, confirm both loaded epochs in `/health`,
and check `/readyz`. Keep known-good artifacts and fingerprints for rollback.

For a schema change, create and review an Alembic revision, test upgrade
on a disposable database, take a backup, and run migrations once before
starting new API instances. Test rollback in staging and consider whether
rolling back would discard writes. Inspect `docker compose logs migrate api`
for startup or schema failures.

## Before an externally reachable deployment

Use a TLS reverse proxy, set explicit CORS origins, enforce a total request
size limit at ingress, configure database connection timeouts and monitor
latency, memory, and database volume growth. Use external secret management
and rotate the API key. The shared key authorizes the whole history, so keep
this deployment private unless you introduce independent identities and
owner checks. Establish upload retention and delete/backup policies before
accepting other operators’ imagery. A multi-instance deployment also needs
a shared rate limiter and a separate inference capacity plan.

GitHub Actions is configured to test Python 3.12 against disposable
PostgreSQL and smoke-test an asset-free Compose stack. Publishing and
public deployment require a separate release decision.

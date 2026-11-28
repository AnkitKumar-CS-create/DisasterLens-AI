# Resume material

Project title suggestion **DisasterLens AI · Full-stack ML application**

- Built PostgreSQL-backed analysis history for a FastAPI satellite imagery
  application using SQLAlchemy and Alembic. Verified atomic result and
  image storage, cursor pagination, and server-generated PDF retrieval
  against PostgreSQL 15.
- Reworked pytest discovery and fixtures so the default suite runs
  asset-independent coverage without trained models or satellite data.
  Added missing-model HTTP 503 tests and an inference concurrency
  regression test.
- Integrated saved analyses into an existing JavaScript dashboard.
  Verified upload, persistence across browser refresh, and reopening a
  saved result in headless Chrome using deterministic test fixtures.
- Added model artifact fingerprints and matched confidence calibration to
  the loaded Stage 2 checkpoint. Prepared a reproducible provisioning and
  training guide for authorized xBD data.
- Configured a private Docker Compose stack with PostgreSQL, a migration
  job and health probes. Added GitHub Actions jobs for database integration
  and Compose smoke checks.

Describe the project as a customization of TerraShield AI by Soyeb
Mohammad. Attribute the original model architecture and historical
metrics to upstream. Use the local verification record for claims about
your implementation. Add production or new model metrics after measuring
them with authorized artifacts.

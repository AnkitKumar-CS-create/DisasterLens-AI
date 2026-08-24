"""Sprint 12: optional API key authentication for the two data-bearing,
compute-heavy endpoints (POST /api/v1/predict, POST /api/v1/report) - the
same endpoint scope already used for rate limiting (see api/rate_limit.py).

Deliberately minimal: a single shared secret compared with a
constant-time check, no accounts, no database, no sessions, no JWTs -
this project has neither user accounts nor per-user data to separate
(see README "Known limitations"), so a shared API key is the right size
of solution for "stop anyone who finds the URL from calling this", not a
claim of multi-tenant access control.

Disabled by default (TERRASHIELD_API_KEY unset/empty) so every existing local/dev
setup keeps working with zero configuration - the same
disabled-by-default-when-unset pattern already used by
TERRASHIELD_RATE_LIMIT_PER_MINUTE<=0. An operator who wants the endpoints
protected sets TERRASHIELD_API_KEY server-side; the frontend then needs the same
key entered once (see app.js's auth-prompt flow), sent back as the
X-API-Key header on every request.
"""

import hmac

from fastapi import Header, HTTPException

from api.config import settings


async def enforce_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency - no-op when no key is configured. Otherwise
    requires the X-API-Key header to match exactly (constant-time
    comparison, so response timing can't be used to guess the key
    character-by-character)."""
    if not settings.api_key:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")

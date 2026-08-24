"""Sprint 8: a plain in-memory per-client sliding-window rate limiter for
the two compute-heavy endpoints (POST /api/v1/predict, POST
/api/v1/report) - deliberately no new dependency (no slowapi/redis), just
a dict of per-client-IP timestamp deques, consistent with "prefer
extending the existing architecture over introducing unnecessary
dependencies."

NOT distributed: state lives in this one process's memory, reset on
restart, not shared across multiple worker processes or replicas. Fine
for this project's documented single-process deployment model (see
README "Deployment" / "Known limitations") - a real multi-worker/
multi-instance production deployment would need a shared store (e.g.
Redis) instead.
"""

import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from api.config import settings

WINDOW_SECONDS = 60.0

# Keyed by client IP; each value is a deque of monotonic request
# timestamps within the last WINDOW_SECONDS. Unbounded number of distinct
# keys is an accepted tradeoff for a single-process prototype deployment
# (see README) - a real deployment behind a shared store would also want
# key eviction, which this intentionally does not implement.
_request_log: dict[str, deque] = defaultdict(deque)


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency - raises 429 (with a Retry-After header) once a
    client exceeds settings.rate_limit_per_minute requests to the endpoint
    it's attached to, within a rolling 60s window. settings.
    rate_limit_per_minute <= 0 disables rate limiting entirely (e.g. for
    local development)."""
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return

    now = time.monotonic()
    key = _client_key(request)
    log = _request_log[key]

    while log and now - log[0] > WINDOW_SECONDS:
        log.popleft()

    if len(log) >= limit:
        retry_after = max(1, int(WINDOW_SECONDS - (now - log[0])))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests/minute). Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    log.append(now)

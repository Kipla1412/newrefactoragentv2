"""Reusable in-memory sliding-window rate limiter for FastAPI endpoints (no Redis)."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse


@dataclass(frozen=True)
class RateLimitConfig:
    enabled: bool = True
    max_requests: int = 60
    window_seconds: int = 60

    @classmethod
    def from_env(cls) -> "RateLimitConfig":
        enabled = os.getenv("API_RATE_LIMIT_ENABLED", "true").strip().lower() not in (
            "false",
            "0",
            "no",
        )
        try:
            max_requests = max(1, int(os.getenv("API_RATE_LIMIT_MAX_REQUESTS", "60")))
        except ValueError:
            max_requests = 60
        try:
            window_seconds = max(1, int(os.getenv("API_RATE_LIMIT_WINDOW_SECONDS", "60")))
        except ValueError:
            window_seconds = 60
        return cls(
            enabled=enabled,
            max_requests=max_requests,
            window_seconds=window_seconds,
        )


def resolve_client_key(request: Request) -> str:
    """Derive an opaque, PHI-free client key from authenticated identity or IP."""
    user = getattr(request.state, "user", None)
    if isinstance(user, dict):
        ident = user.get("sub") or user.get("client_id")
        if ident:
            digest = hashlib.sha256(str(ident).encode("utf-8")).hexdigest()[:24]
            return f"user:{digest}"

    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    host = forwarded or (request.client.host if request.client else "unknown")
    digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:24]
    return f"ip:{digest}"


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter backed by process memory."""

    def __init__(
        self,
        config: RateLimitConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or RateLimitConfig.from_env()
        self._clock = clock or time.monotonic
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Check and record one request for client_key.

        Returns:
            (allowed, retry_after_seconds)
        """
        if not self.config.enabled:
            return True, 0

        now = self._clock()
        window = float(self.config.window_seconds)
        limit = self.config.max_requests

        with self._lock:
            q = self._buckets[client_key]
            while q and (now - q[0]) >= window:
                q.popleft()

            if len(q) >= limit:
                retry_after = max(1, int(window - (now - q[0])) + 1)
                return False, retry_after

            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def require_rate_limit(limiter: InMemoryRateLimiter | None = None):
    """FastAPI dependency for route-level rate limiting."""
    active_limiter = limiter or InMemoryRateLimiter()

    async def _dependency(request: Request) -> None:
        key = resolve_client_key(request)
        allowed, retry_after = active_limiter.allow(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency


def rate_limit_response(retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": "Rate limit exceeded. Please try again later."},
        headers={"Retry-After": str(retry_after)},
    )

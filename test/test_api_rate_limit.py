from __future__ import annotations

import json
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import api.main as main_mod
from api.rate_limit import (
    InMemoryRateLimiter,
    RateLimitConfig,
    rate_limit_response,
    resolve_client_key,
)


def _build_rate_limited_app(
    limiter: InMemoryRateLimiter,
    token_map: dict[str, dict] | None = None,
) -> FastAPI:
    tokens = token_map or {
        "tok-a": {"sub": "clinician-a", "permissions": ["consultagent:chat"]},
        "tok-b": {"sub": "clinician-b", "permissions": ["consultagent:chat"]},
    }
    app = FastAPI()
    app.state.rate_limiter = limiter

    @app.middleware("http")
    async def _rate_limit_mw(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            key = resolve_client_key(request)
            allowed, retry_after = app.state.rate_limiter.allow(key)
            if not allowed:
                return rate_limit_response(retry_after)
        return await call_next(request)

    @app.middleware("http")
    async def _auth_mw(request: Request, call_next):
        if request.url.path == "/health":
            return await call_next(request)
        auth = request.headers.get("Authorization") or ""
        if not auth.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "Missing authentication token"})
        tok = auth.split(" ", 1)[1]
        if tok not in tokens:
            return JSONResponse(status_code=401, content={"detail": "Invalid or expired token"})
        request.state.user = tokens[tok]
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/agents/discharge-qa")
    async def discharge_qa_stub():
        return {"decision": "handoff"}

    @app.post("/api/agent/demographics")
    async def demographics_stub():
        return {"status": "ok"}

    return app


class TestRateLimiterUnit:
    def test_config_from_env(self, monkeypatch):
        monkeypatch.setenv("API_RATE_LIMIT_ENABLED", "true")
        monkeypatch.setenv("API_RATE_LIMIT_MAX_REQUESTS", "12")
        monkeypatch.setenv("API_RATE_LIMIT_WINDOW_SECONDS", "30")
        cfg = RateLimitConfig.from_env()
        assert cfg.enabled is True
        assert cfg.max_requests == 12
        assert cfg.window_seconds == 30

    def test_window_reset_with_clock(self):
        now = [100.0]
        limiter = InMemoryRateLimiter(
            RateLimitConfig(enabled=True, max_requests=2, window_seconds=10),
            clock=lambda: now[0],
        )
        assert limiter.allow("user:abc") == (True, 0)
        assert limiter.allow("user:abc") == (True, 0)
        allowed, retry_after = limiter.allow("user:abc")
        assert allowed is False
        assert retry_after >= 1

        # Advance past 10-second window -> bucket resets
        now[0] = 111.0
        assert limiter.allow("user:abc") == (True, 0)


class TestFastAPIRateLimiting:
    def test_requests_within_and_exceeding_limit(self):
        limiter = InMemoryRateLimiter(RateLimitConfig(enabled=True, max_requests=3, window_seconds=60))
        app = _build_rate_limited_app(limiter)

        with TestClient(app) as client:
            for _ in range(3):
                r = client.post(
                    "/api/agents/discharge-qa",
                    headers={"Authorization": "Bearer tok-a"},
                    json={"patient_id": "pt-1", "question": "When can I shower?"},
                )
                assert r.status_code == 200

            r4 = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer tok-a"},
                json={"patient_id": "pt-2", "question": "When can I shower?"},
            )
            assert r4.status_code == 429
            assert "Rate limit exceeded" in r4.json()["detail"]
            assert int(r4.headers["Retry-After"]) >= 1

            # Verify no raw patient_id or PHI stored in rate-limit keys
            stored_keys = json.dumps(list(limiter._buckets.keys()))
            assert "pt-1" not in stored_keys
            assert "pt-2" not in stored_keys
            assert "clinician-a" not in stored_keys

    def test_separate_clients_have_independent_limits(self):
        limiter = InMemoryRateLimiter(RateLimitConfig(enabled=True, max_requests=2, window_seconds=60))
        app = _build_rate_limited_app(limiter)

        with TestClient(app) as client:
            for _ in range(2):
                assert client.post("/api/agents/discharge-qa", headers={"Authorization": "Bearer tok-a"}).status_code == 200
            assert client.post("/api/agents/discharge-qa", headers={"Authorization": "Bearer tok-a"}).status_code == 429

            # Client B is unaffected
            assert client.post("/api/agents/discharge-qa", headers={"Authorization": "Bearer tok-b"}).status_code == 200

    def test_unauthenticated_requests_return_401(self):
        limiter = InMemoryRateLimiter(RateLimitConfig(enabled=True, max_requests=1, window_seconds=60))
        app = _build_rate_limited_app(limiter)

        with TestClient(app) as client:
            r = client.post("/api/agents/discharge-qa", json={"patient_id": "pt-1", "question": "hi"})
            assert r.status_code == 401

    def test_existing_endpoints_compatibility_and_main_app_wiring(self):
        limiter = InMemoryRateLimiter(RateLimitConfig(enabled=True, max_requests=1, window_seconds=60))
        app = _build_rate_limited_app(limiter)

        with TestClient(app) as client:
            # First /api/ call succeeds, second /api/ call across agent routes hits shared limit
            assert client.post("/api/agent/demographics", headers={"Authorization": "Bearer tok-a"}).status_code == 200
            assert client.post("/api/agents/discharge-qa", headers={"Authorization": "Bearer tok-a"}).status_code == 429
            # /health is never rate-limited
            assert client.get("/health").status_code == 200

        # Also verify main_mod.app has rate_limiter attached and /health works
        assert hasattr(main_mod.app.state, "rate_limiter")
        with TestClient(main_mod.app) as real_client:
            assert real_client.get("/health").status_code == 200

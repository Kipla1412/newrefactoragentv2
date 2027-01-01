from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from services.medplum_client import (
    ALLOWED_FHIR_RESOURCES,
    DEFAULT_MEDPLUM_FHIR_BASE,
    RECORD_KEY_SYSTEM,
    MedplumAuthError,
    MedplumSettings,
    ReadOnlyMedplumClient,
)

TEST_UUID = "11111111-1111-1111-1111-111111111111"


def _make_settings(**overrides) -> MedplumSettings:
    defaults = {
        "base": DEFAULT_MEDPLUM_FHIR_BASE,
        "email": "clinician@example.test",
        "password": "synthetic-test-password-only",
        "project": "PattaCare",
    }
    defaults.update(overrides)
    return MedplumSettings(**defaults)


class TestMedplumClientConfigAndSecurity:
    def test_from_env_and_url_normalization(self, monkeypatch):
        monkeypatch.setenv("MEDPLUM_BASE", "https://app.pattacare.com")
        monkeypatch.setenv("MEDPLUM_EMAIL", "user@example.test")
        monkeypatch.setenv("MEDPLUM_PASSWORD", "super-secret-value")
        monkeypatch.setenv("MEDPLUM_PROJECT", "PattaCare")

        client = ReadOnlyMedplumClient()
        assert client.auth_base_url == "https://app.pattacare.com"
        assert client.fhir_base_url == "https://app.pattacare.com/fhir/R4"
        assert "super-secret-value" not in repr(client.settings)
        assert "super-secret-value" not in repr(client)

    def test_discharge_qa_uses_readonly_medplum_only(self):
        dqa_dir = Path(__file__).resolve().parents[1] / "customagents" / "discharge_qa"
        for py_file in dqa_dir.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            assert "client.post" not in text
            assert "client.put" not in text
            assert "client.delete" not in text


class TestMedplumPKCEAuthAndRefresh:
    @pytest.mark.asyncio
    async def test_pkce_login_with_project_selection_and_token_reuse(self):
        calls: list[tuple[str, str]] = []
        captured_challenge = {}

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, request.url.path))
            if request.url.path == "/auth/login":
                body = json.loads(request.content.decode("utf-8"))
                assert body["codeChallengeMethod"] == "S256"
                captured_challenge["value"] = body["codeChallenge"]
                return httpx.Response(
                    200,
                    json={
                        "login": "login-123",
                        "memberships": [
                            {"id": "prof-other", "project": {"reference": "Project/p0", "display": "Other"}},
                            {"id": "prof-patta", "project": {"reference": "Project/p1", "display": "PattaCare"}},
                        ],
                    },
                )
            if request.url.path == "/auth/profile":
                body = json.loads(request.content.decode("utf-8"))
                assert body["profile"] == "prof-patta"
                return httpx.Response(200, json={"code": "auth-code-1"})
            if request.url.path == "/oauth2/token":
                form = parse_qs(request.content.decode("utf-8"))
                assert form["grant_type"] == ["authorization_code"]
                verifier = form["code_verifier"][0]
                expected = (
                    base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
                    .rstrip(b"=")
                    .decode("ascii")
                )
                assert expected == captured_challenge["value"]
                return httpx.Response(
                    200,
                    json={"access_token": "tok-abc", "refresh_token": "ref-1", "expires_in": 3600},
                )
            if request.url.path == f"/fhir/R4/Patient/{TEST_UUID}":
                assert request.headers["Authorization"] == "Bearer tok-abc"
                return httpx.Response(200, json={"resourceType": "Patient", "id": TEST_UUID})
            return httpx.Response(404, json={})

        client = ReadOnlyMedplumClient(
            settings=_make_settings(),
            transport=httpx.MockTransport(handler),
        )
        p1 = await client.get_patient(TEST_UUID)
        p2 = await client.get_patient(TEST_UUID)
        await client.aclose()

        assert p1 is not None and p1["id"] == TEST_UUID
        assert p2 is not None and p2["id"] == TEST_UUID
        # Login ran once; second call reused cached access_token
        assert calls.count(("POST", "/auth/login")) == 1
        assert calls.count(("GET", f"/fhir/R4/Patient/{TEST_UUID}")) == 2

    @pytest.mark.asyncio
    async def test_refresh_token_used_on_401(self):
        token_state = {"current": "tok-initial", "refreshed": False}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/auth/login":
                return httpx.Response(200, json={"code": "code-1"})
            if request.url.path == "/oauth2/token":
                form = parse_qs(request.content.decode("utf-8"))
                if form["grant_type"] == ["authorization_code"]:
                    return httpx.Response(
                        200,
                        json={"access_token": "tok-initial", "refresh_token": "ref-xyz", "expires_in": 3600},
                    )
                if form["grant_type"] == ["refresh_token"]:
                    assert form["refresh_token"] == ["ref-xyz"]
                    token_state["current"] = "tok-refreshed"
                    token_state["refreshed"] = True
                    return httpx.Response(
                        200,
                        json={"access_token": "tok-refreshed", "refresh_token": "ref-xyz", "expires_in": 3600},
                    )
            if request.url.path == f"/fhir/R4/Patient/{TEST_UUID}":
                if request.headers["Authorization"] == "Bearer tok-initial":
                    return httpx.Response(401, json={"issue": [{"diagnostics": "expired"}]})
                return httpx.Response(200, json={"resourceType": "Patient", "id": TEST_UUID})
            return httpx.Response(404, json={})

        client = ReadOnlyMedplumClient(
            settings=_make_settings(),
            transport=httpx.MockTransport(handler),
        )
        res = await client.get_patient(TEST_UUID)
        await client.aclose()

        assert token_state["refreshed"] is True
        assert res is not None and res["id"] == TEST_UUID

    @pytest.mark.asyncio
    async def test_auth_error_never_leaks_password(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "invalid_credentials"})

        secret_pw = "very-secret-test-pw"
        client = ReadOnlyMedplumClient(
            settings=_make_settings(password=secret_pw),
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(MedplumAuthError) as exc_info:
            await client.get_patient(TEST_UUID)
        await client.aclose()
        assert secret_pw not in str(exc_info.value)


class TestMedplumReadOnlyFHIROperations:
    @pytest.mark.asyncio
    async def test_get_patient_by_record_key_and_all_supported_resources(self):
        fhir_methods: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/auth/login":
                return httpx.Response(200, json={"code": "c1"})
            if request.url.path == "/oauth2/token":
                return httpx.Response(200, json={"access_token": "tok-1", "expires_in": 3600})
            if request.url.path.startswith("/fhir/R4/"):
                fhir_methods.append(request.method)
                rtype = request.url.path.split("/fhir/R4/", 1)[1].split("/", 1)[0]
                if rtype == "Patient":
                    assert request.url.params.get("_tag") == f"{RECORD_KEY_SYSTEM}|PT-TEST-01"
                    return httpx.Response(
                        200,
                        json={
                            "resourceType": "Bundle",
                            "entry": [{"resource": {"resourceType": "Patient", "id": TEST_UUID}}],
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "resourceType": "Bundle",
                        "entry": [{"resource": {"resourceType": rtype, "id": f"{rtype.lower()}-1"}}],
                    },
                )
            return httpx.Response(404, json={})

        client = ReadOnlyMedplumClient(
            settings=_make_settings(),
            transport=httpx.MockTransport(handler),
        )
        bundle = await client.get_patient_clinical_bundle("PT-TEST-01")
        await client.aclose()

        assert bundle["patient"]["id"] == TEST_UUID
        for rtype in ALLOWED_FHIR_RESOURCES - {"Patient"}:
            assert len(bundle["resources"][rtype]) == 1
            assert bundle["resources"][rtype][0]["resourceType"] == rtype
        assert all(m == "GET" for m in fhir_methods)

    @pytest.mark.asyncio
    async def test_disallows_unsupported_resource_and_unscoped_search(self):
        client = ReadOnlyMedplumClient(
            settings=_make_settings(),
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
        )
        with pytest.raises(ValueError):
            await client.search_patient_resources("Bundle", TEST_UUID)

        with pytest.raises(ValueError):
            await client.search_patient_resources("Patient", "")

        await client.aclose()

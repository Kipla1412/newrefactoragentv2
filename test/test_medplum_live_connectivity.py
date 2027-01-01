from __future__ import annotations

import os
from pathlib import Path

import httpx
import jwt
import pytest
from dotenv import load_dotenv

from services.medplum_client import MedplumSettings, ReadOnlyMedplumClient

AGENTS_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = AGENTS_DIR / ".env"

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_MEDPLUM_TEST") != "1",
    reason="Controlled live Medplum connectivity test runs only when RUN_LIVE_MEDPLUM_TEST=1",
)


class _GetOnlyAuditTransport(httpx.AsyncHTTPTransport):
    """Wraps AsyncHTTPTransport to record HTTP methods and enforce GET-only on /fhir/R4/."""

    def __init__(self) -> None:
        super().__init__()
        self.fhir_calls: list[tuple[str, str]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if "/fhir/R4/" in request.url.path:
            assert request.method == "GET", f"Non-GET FHIR request blocked: {request.method}"
            # Ensure no bulk Patient listing without _id or _tag
            if request.url.path.rstrip("/").endswith("/fhir/R4/Patient"):
                assert (
                    "_id" in request.url.params or "_tag" in request.url.params
                ), "Bulk Patient search without _id or _tag is disallowed"
            self.fhir_calls.append((request.method, request.url.path))
        return await super().handle_async_request(request)


@pytest.mark.asyncio
async def test_controlled_live_medplum_connectivity():
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)

    settings = MedplumSettings.from_env()
    assert settings.email and settings.password, "MEDPLUM_EMAIL and MEDPLUM_PASSWORD required in .env"
    assert settings.project == "PattaCare", f"Expected MEDPLUM_PROJECT=PattaCare, got {settings.project!r}"

    transport = _GetOnlyAuditTransport()
    client = ReadOnlyMedplumClient(settings=settings, transport=transport)

    try:
        # 1. Authenticate via PKCE
        token = await client.get_access_token()
        assert bool(token)

        # 2. Verify authenticated project via /auth/me (without printing tokens or PII)
        http = client._get_http()
        me_resp = await http.get(
            f"{client.auth_base_url}/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_resp.status_code == 200, f"/auth/me returned HTTP {me_resp.status_code}"
        me_data = me_resp.json()
        project_name = (me_data.get("project") or {}).get("name")
        assert project_name == "PattaCare", f"Authenticated project mismatch: {project_name!r}"

        # Also inspect unverified JWT claims only to confirm non-empty sub/profile
        claims = jwt.decode(token, options={"verify_signature": False})
        assert claims.get("profile") or claims.get("sub")

        # 3. Retrieve one specifically authorized test patient if configured,
        #    otherwise verify single-patient GET endpoint with a synthetic non-existent UUID.
        test_patient_id = os.getenv("MEDPLUM_TEST_PATIENT_ID", "").strip()
        if test_patient_id:
            bundle = await client.get_patient_clinical_bundle(test_patient_id)
            patient_found = bundle.get("patient") is not None
            resource_counts = {
                rtype: len(items)
                for rtype, items in (bundle.get("resources") or {}).items()
            }
            print(
                f"\n[LIVE MEDPLUM] auth=OK project={project_name} "
                f"patient_found={patient_found} resource_counts={resource_counts} "
                f"fhir_methods={sorted({m for m, _ in transport.fhir_calls})}"
            )
            assert patient_found is True
        else:
            synthetic_missing_id = "00000000-0000-0000-0000-000000000000"
            res = await client.get_patient(synthetic_missing_id)
            assert res is None
            print(
                f"\n[LIVE MEDPLUM] auth=OK project={project_name} "
                f"patient_lookup=synthetic_404_verified "
                f"fhir_methods={sorted({m for m, _ in transport.fhir_calls})}"
            )

        assert all(m == "GET" for m, _ in transport.fhir_calls)
    finally:
        await client.aclose()

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MEDPLUM_FHIR_BASE = "https://app.pattacare.com/fhir/R4"
RECORD_KEY_SYSTEM = "https://pattacare.com/fhir/record-key"
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

ALLOWED_FHIR_RESOURCES: frozenset[str] = frozenset({
    "Patient",
    "Procedure",
    "EpisodeOfCare",
    "QuestionnaireResponse",
    "Observation",
    "RiskAssessment",
    "Flag",
    "DocumentReference",
    "MedicationRequest",
    "Provenance",
})


class MedplumAuthError(RuntimeError):
    """Raised when Medplum authentication fails. Never includes credentials or tokens."""


class MedplumRequestError(RuntimeError):
    """Raised when a read-only Medplum FHIR GET request fails."""


def _normalize_urls(base: str) -> tuple[str, str]:
    """Return (auth_base_url, fhir_base_url) from MEDPLUM_BASE."""
    cleaned = (base or DEFAULT_MEDPLUM_FHIR_BASE).strip().rstrip("/")
    if cleaned.endswith("/fhir/R4"):
        auth_base = cleaned[: -len("/fhir/R4")]
        fhir_base = cleaned
    else:
        auth_base = cleaned
        fhir_base = f"{cleaned}/fhir/R4"
    return auth_base, fhir_base


def _generate_pkce_pair() -> tuple[str, str]:
    """Generate (code_verifier, S256_code_challenge) for PKCE."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _is_uuid(value: str) -> bool:
    return bool(_UUID_RE.match((value or "").strip()))


@dataclass
class MedplumSettings:
    """Medplum connection settings loaded from environment variables."""

    base: str
    email: str
    password: str
    project: str = ""
    timeout: float = 15.0

    def __repr__(self) -> str:
        return (
            f"MedplumSettings(base={self.base!r}, project={self.project!r}, "
            f"has_email={bool(self.email)}, has_password={bool(self.password)})"
        )

    @classmethod
    def from_env(cls) -> "MedplumSettings":
        return cls(
            base=os.getenv("MEDPLUM_BASE", DEFAULT_MEDPLUM_FHIR_BASE).strip()
            or DEFAULT_MEDPLUM_FHIR_BASE,
            email=os.getenv("MEDPLUM_EMAIL", "").strip(),
            password=os.getenv("MEDPLUM_PASSWORD", ""),
            project=os.getenv("MEDPLUM_PROJECT", "").strip(),
        )


class ReadOnlyMedplumClient:
    """Reusable read-only Medplum FHIR R4 client using PKCE authentication.

    - Issues ONLY HTTP GET requests to /fhir/R4 endpoints.
    - Enforces single-patient scoping on all searches (never downloads all patients).
    - Never exposes credentials or access tokens in logs, repr, or exceptions.
    """

    def __init__(
        self,
        settings: MedplumSettings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or MedplumSettings.from_env()
        self.auth_base_url, self.fhir_base_url = _normalize_urls(self.settings.base)
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._token_lock = asyncio.Lock()
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._expires_at: float = 0.0

    def __repr__(self) -> str:
        return (
            f"ReadOnlyMedplumClient(fhir_base_url={self.fhir_base_url!r}, "
            f"authenticated={bool(self._access_token)})"
        )

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            kwargs: dict[str, Any] = {"timeout": self.settings.timeout}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._http = httpx.AsyncClient(**kwargs)
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    def _token_is_valid(self) -> bool:
        if not self._access_token:
            return False
        if self._expires_at and time.monotonic() >= self._expires_at:
            return False
        return True

    def _store_token_payload(self, data: dict[str, Any]) -> str:
        token = data.get("access_token")
        if not token or not isinstance(token, str):
            raise MedplumAuthError("Medplum token response did not include an access_token.")
        self._access_token = token
        if data.get("refresh_token"):
            self._refresh_token = str(data["refresh_token"])
        expires_in = data.get("expires_in")
        if isinstance(expires_in, (int, float)) and expires_in > 0:
            self._expires_at = time.monotonic() + max(float(expires_in) - 30.0, 5.0)
        else:
            self._expires_at = time.monotonic() + 3300.0
        return token

    @staticmethod
    def _select_membership(
        memberships: list[dict[str, Any]],
        project_hint: str,
    ) -> dict[str, Any]:
        if not memberships:
            raise MedplumAuthError("Medplum login returned no project memberships.")
        if not project_hint:
            if len(memberships) == 1:
                return memberships[0]
            raise MedplumAuthError(
                "Medplum account has multiple projects; set MEDPLUM_PROJECT."
            )

        hint_lower = project_hint.strip().lower()
        for m in memberships:
            proj = m.get("project") or {}
            ref = str(proj.get("reference") or "").lower()
            display = str(proj.get("display") or "").lower()
            if hint_lower in (ref, display) or ref == f"project/{hint_lower}":
                return m
        raise MedplumAuthError("Configured MEDPLUM_PROJECT did not match any membership.")

    async def _refresh_with_refresh_token(self) -> str | None:
        if not self._refresh_token:
            return None
        client = self._get_http()
        try:
            resp = await client.post(
                f"{self.auth_base_url}/oauth2/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": self._refresh_token,
                    "client_id": "",
                },
            )
            if resp.status_code != 200:
                return None
            return self._store_token_payload(resp.json())
        except Exception:
            return None

    async def _authenticate_pkce(self) -> str:
        if not self.settings.email or not self.settings.password:
            raise MedplumAuthError(
                "MEDPLUM_EMAIL and MEDPLUM_PASSWORD must be configured."
            )

        client = self._get_http()
        verifier, challenge = _generate_pkce_pair()

        try:
            login_resp = await client.post(
                f"{self.auth_base_url}/auth/login",
                json={
                    "email": self.settings.email,
                    "password": self.settings.password,
                    "codeChallengeMethod": "S256",
                    "codeChallenge": challenge,
                    "clientId": "",
                    "scope": "openid",
                },
            )
            if login_resp.status_code >= 400:
                raise MedplumAuthError(
                    f"Medplum login failed with HTTP {login_resp.status_code}."
                )
            login_data = login_resp.json()
            code = login_data.get("code")

            if not code and login_data.get("login") and login_data.get("memberships"):
                chosen = self._select_membership(
                    login_data["memberships"],
                    self.settings.project,
                )
                prof_resp = await client.post(
                    f"{self.auth_base_url}/auth/profile",
                    json={
                        "login": login_data["login"],
                        "profile": chosen["id"],
                    },
                )
                if prof_resp.status_code >= 400:
                    raise MedplumAuthError(
                        f"Medplum profile selection failed with HTTP {prof_resp.status_code}."
                    )
                code = prof_resp.json().get("code")

            if not code:
                raise MedplumAuthError("Medplum login did not return an authorization code.")

            tok_resp = await client.post(
                f"{self.auth_base_url}/oauth2/token",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "client_id": "",
                    "redirect_uri": "",
                    "code_verifier": verifier,
                },
            )
            if tok_resp.status_code >= 400:
                raise MedplumAuthError(
                    f"Medplum token exchange failed with HTTP {tok_resp.status_code}."
                )
            return self._store_token_payload(tok_resp.json())
        except MedplumAuthError:
            raise
        except httpx.HTTPError as exc:
            raise MedplumAuthError(
                f"Medplum authentication request error ({type(exc).__name__})."
            ) from exc

    async def get_access_token(self, force_refresh: bool = False) -> str:
        async with self._token_lock:
            if not force_refresh and self._token_is_valid():
                return self._access_token  # type: ignore[return-value]

            if self._refresh_token:
                refreshed = await self._refresh_with_refresh_token()
                if refreshed:
                    return refreshed

            return await self._authenticate_pkce()

    @staticmethod
    def _validate_resource_type(resource_type: str) -> str:
        if resource_type not in ALLOWED_FHIR_RESOURCES:
            raise ValueError(
                f"Unsupported or disallowed FHIR resource type: {resource_type!r}"
            )
        return resource_type

    async def _fhir_get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> dict[str, Any] | None:
        """Issue an authenticated HTTP GET against the FHIR R4 endpoint."""
        client = self._get_http()
        token = await self.get_access_token()
        url = f"{self.fhir_base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/fhir+json",
        }

        try:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code == 401:
                token = await self.get_access_token(force_refresh=True)
                headers["Authorization"] = f"Bearer {token}"
                resp = await client.get(url, params=params, headers=headers)

            if allow_404 and resp.status_code == 404:
                return None
            if resp.status_code >= 400:
                logger.warning("Medplum GET %s returned HTTP %s", path.split("?")[0], resp.status_code)
                raise MedplumRequestError(
                    f"Medplum GET {path.split('?')[0]} failed with HTTP {resp.status_code}."
                )
            return resp.json() if resp.content else {}
        except (MedplumAuthError, MedplumRequestError):
            raise
        except httpx.HTTPError as exc:
            raise MedplumRequestError(
                f"Medplum GET {path.split('?')[0]} failed ({type(exc).__name__})."
            ) from exc

    async def get_resource(
        self,
        resource_type: str,
        resource_id: str,
    ) -> dict[str, Any] | None:
        """Read a single FHIR resource by Medplum UUID or PattaCare record-key tag."""
        rtype = self._validate_resource_type(resource_type)
        rid = (resource_id or "").strip()
        if not rid:
            raise ValueError("resource_id is required.")

        if _is_uuid(rid):
            found = await self._fhir_get(f"{rtype}/{rid}", allow_404=True)
            if found is not None:
                return found

        bundle = await self._fhir_get(
            rtype,
            params={"_tag": f"{RECORD_KEY_SYSTEM}|{rid}", "_count": 2},
        )
        entries = [
            e["resource"]
            for e in (bundle or {}).get("entry", [])
            if isinstance(e, dict) and isinstance(e.get("resource"), dict)
        ]
        return entries[0] if entries else None

    async def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        """Retrieve a single Patient resource by UUID or PattaCare record-key."""
        return await self.get_resource("Patient", patient_id)

    async def search_patient_resources(
        self,
        resource_type: str,
        patient_id: str,
        *,
        params: dict[str, Any] | None = None,
        count: int = 50,
    ) -> list[dict[str, Any]]:
        """Search a supported FHIR resource strictly scoped to one patient."""
        rtype = self._validate_resource_type(resource_type)
        pid = (patient_id or "").strip()
        if not pid:
            raise ValueError("patient_id is required; downloading all patients is disallowed.")

        query: dict[str, Any] = dict(params or {})
        query.setdefault("_count", min(max(int(count), 1), 200))

        if rtype == "Patient":
            if _is_uuid(pid):
                query["_id"] = pid
            else:
                query["_tag"] = f"{RECORD_KEY_SYSTEM}|{pid}"
        else:
            ref = pid if pid.startswith("Patient/") else f"Patient/{pid}"
            if rtype == "EpisodeOfCare":
                query.setdefault("patient", ref)
            else:
                query.setdefault("subject", ref)

        bundle = await self._fhir_get(rtype, params=query)
        return [
            e["resource"]
            for e in (bundle or {}).get("entry", [])
            if isinstance(e, dict) and isinstance(e.get("resource"), dict)
        ]

    async def search_episode_provenance(self, episode_id: str) -> list[dict[str, Any]]:
        """Retrieve Provenance resources targeting a specific EpisodeOfCare (GET only)."""
        eid = (episode_id or "").strip()
        if not eid:
            return []
        target = eid if eid.startswith("EpisodeOfCare/") else f"EpisodeOfCare/{eid}"
        try:
            bundle = await self._fhir_get(
                "Provenance",
                params={"target": target, "_count": 20},
                allow_404=True,
            )
        except MedplumRequestError as exc:
            logger.warning("Provenance lookup failed for episode: %s", type(exc).__name__)
            return []
        return [
            e["resource"]
            for e in (bundle or {}).get("entry", [])
            if isinstance(e, dict) and isinstance(e.get("resource"), dict)
        ]

    def _extract_same_origin_binary_id(self, url_or_ref: str) -> str | None:
        """Return Binary resource ID only if url_or_ref is same-origin Medplum Binary."""
        raw = (url_or_ref or "").strip()
        if not raw or raw.startswith("data:"):
            return None

        if raw.startswith("Binary/"):
            bid = raw[len("Binary/"):].split("?")[0].strip("/")
            return bid if bid and "/" not in bid else None

        parsed = urlparse(raw)
        if not parsed.scheme and not parsed.netloc:
            return None

        base_parsed = urlparse(self.fhir_base_url)
        if (parsed.scheme.lower(), parsed.netloc.lower()) != (
            base_parsed.scheme.lower(),
            base_parsed.netloc.lower(),
        ):
            return None

        match = re.search(r"/Binary/([^/?#]+)$", parsed.path)
        return match.group(1) if match else None

    async def get_binary_text(self, url_or_ref: str) -> str | None:
        """Safely fetch text content from a same-origin Medplum Binary resource (GET only)."""
        binary_id = self._extract_same_origin_binary_id(url_or_ref)
        if not binary_id:
            return None

        try:
            binary = await self._fhir_get(f"Binary/{binary_id}", allow_404=True)
        except MedplumRequestError:
            return None
        if not isinstance(binary, dict):
            return None

        content_type = str(binary.get("contentType") or "").strip().lower()
        if content_type and not (
            content_type.startswith("text/")
            or content_type in ("application/json", "application/fhir+json")
        ):
            return None

        raw_data = binary.get("data")
        if not isinstance(raw_data, str) or not raw_data.strip():
            return None

        try:
            decoded = base64.b64decode(raw_data, validate=True).decode("utf-8").strip()
            return decoded or None
        except Exception:
            if not content_type or content_type.startswith("text/"):
                return raw_data.strip() or None
            return None

    async def get_patient_clinical_bundle(self, patient_id: str) -> dict[str, Any]:
        """Retrieve a single patient's demographic and clinical records (GET only)."""
        patient = await self.get_patient(patient_id)
        if not patient:
            return {"patient": None, "resources": {}}

        resolved_id = str(patient.get("id") or patient_id)
        resource_types = (
            "Procedure",
            "EpisodeOfCare",
            "QuestionnaireResponse",
            "Observation",
            "RiskAssessment",
            "Flag",
            "DocumentReference",
            "MedicationRequest",
        )
        results = await asyncio.gather(
            *(self.search_patient_resources(rt, resolved_id) for rt in resource_types)
        )
        resources = dict(zip(resource_types, results))

        # Fetch Provenance for EpisodeOfCare resources (read-only GET)
        episodes = resources.get("EpisodeOfCare") or []
        provenances: list[dict[str, Any]] = []
        if episodes:
            prov_lists = await asyncio.gather(
                *(
                    self.search_episode_provenance(str(ep.get("id") or ""))
                    for ep in episodes
                    if isinstance(ep, dict) and ep.get("id")
                )
            )
            for plist in prov_lists:
                provenances.extend(plist)
        resources["Provenance"] = provenances

        # Safely resolve same-origin Binary attachment.url references when attachment.data is absent
        resolved_binaries: dict[str, str] = {}
        binary_urls: list[str] = []
        for doc in resources.get("DocumentReference") or []:
            if not isinstance(doc, dict):
                continue
            for content in doc.get("content") or []:
                att = (content or {}).get("attachment") or {}
                att_url = str(att.get("url") or "").strip()
                if not att.get("data") and att_url and self._extract_same_origin_binary_id(att_url):
                    if att_url not in binary_urls:
                        binary_urls.append(att_url)
        if binary_urls:
            fetched = await asyncio.gather(*(self.get_binary_text(u) for u in binary_urls))
            for u, text in zip(binary_urls, fetched):
                if text:
                    resolved_binaries[u] = text

        bundle_out: dict[str, Any] = {
            "patient": patient,
            "resources": resources,
        }
        if resolved_binaries:
            bundle_out["_resolved_binary_texts"] = resolved_binaries
        return bundle_out

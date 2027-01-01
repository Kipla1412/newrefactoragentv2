from __future__ import annotations

import base64
import importlib.util as _importlib_util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

if "tomli" not in sys.modules and _importlib_util.find_spec("tomli") is None:
    import tomllib as _tomllib
    sys.modules["tomli"] = _tomllib

for _opt_mod, _attrs in (
    ("sarvamai", {"AsyncSarvamAI": object}),
    ("soundfile", {}),
    ("platformdirs", {
        "user_config_dir": lambda *a, **kw: "/tmp/pattacare-config",
        "user_data_dir": lambda *a, **kw: "/tmp/pattacare-data",
    }),
    ("litellm", {"acompletion": None, "completion": None, "__path__": []}),
    ("litellm.exceptions", {
        "APIConnectionError": Exception,
        "APIError": Exception,
        "AuthenticationError": Exception,
        "BadRequestError": Exception,
        "InternalServerError": Exception,
        "NotFoundError": Exception,
        "RateLimitError": Exception,
        "ServiceUnavailableError": Exception,
        "Timeout": Exception,
    }),
    ("fastmcp", {"Client": object, "__path__": []}),
    ("fastmcp.client", {"__path__": []}),
    ("fastmcp.client.transports", {
        "SSETransport": object,
        "StdioTransport": object,
        "StreamableHttpTransport": object,
    }),
    ("tiktoken", {
        "get_encoding": lambda *a, **kw: SimpleNamespace(encode=lambda s: str(s).split()),
        "encoding_for_model": lambda *a, **kw: SimpleNamespace(encode=lambda s: str(s).split()),
    }),
    ("modal", {"App": SimpleNamespace(lookup=lambda *a, **kw: None), "Function": SimpleNamespace(from_name=lambda *a, **kw: None)}),
    ("mlflow", {
        "__path__": [],
        "set_tracking_uri": lambda *a, **kw: None,
        "set_experiment": lambda *a, **kw: None,
        "start_run": lambda *a, **kw: SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *x: None, info=SimpleNamespace(run_id="test")),
        "end_run": lambda *a, **kw: None,
        "log_param": lambda *a, **kw: None,
        "log_params": lambda *a, **kw: None,
        "log_metric": lambda *a, **kw: None,
        "set_tag": lambda *a, **kw: None,
        "set_tags": lambda *a, **kw: None,
        "entities": SimpleNamespace(SpanType=SimpleNamespace(AGENT="AGENT", LLM="LLM", TOOL="TOOL")),
        "start_span": lambda *a, **kw: SimpleNamespace(__enter__=lambda s: SimpleNamespace(trace_id="test", set_inputs=lambda *x: None, set_outputs=lambda *x: None, set_attribute=lambda *x: None), __exit__=lambda s, *x: None),
    }),
):
    if _opt_mod not in sys.modules:
        try:
            _spec = _importlib_util.find_spec(_opt_mod)
        except ModuleNotFoundError:
            _spec = None
        if _spec is None:
            _mod = types.ModuleType(_opt_mod)
            for _k, _v in _attrs.items():
                setattr(_mod, _k, _v)
            sys.modules[_opt_mod] = _mod

from agent.session import Session  # noqa: E402
from api.routers.discharge_qa import router as discharge_qa_router  # noqa: E402
from config.loader import load_config  # noqa: E402
from customagents.discharge_qa.schemas import DischargeQAResponse  # noqa: E402
from customagents.factory import AgentFactory  # noqa: E402
from services.medplum_client import MedplumSettings, ReadOnlyMedplumClient  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATIENT_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
PATIENT_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


class _FakeSessionManager:
    async def get_session(self, *, user_id: str, session_id: str, config, **kwargs):
        sess = Session(config)
        sess.session_id = session_id
        sess.user_id = user_id
        return sess


def _build_test_app(medplum_client: ReadOnlyMedplumClient, user_claims: dict | None = None) -> FastAPI:
    app = FastAPI()
    app.state.config = load_config(PROJECT_ROOT)
    app.state.session_manager = _FakeSessionManager()
    app.state.medplum_client = medplum_client

    @app.middleware("http")
    async def _auth_mw(request: Request, call_next):
        auth = request.headers.get("Authorization")
        if not auth or not auth.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "Missing authentication token"})
        request.state.user = user_claims or {
            "sub": "user-1",
            "permissions": ["consultagent:chat"],
        }
        request.state.token = auth.split(" ", 1)[1]
        return await call_next(request)

    app.include_router(discharge_qa_router, prefix="/api")
    return app


def _make_medplum(
    *,
    patients: dict[str, dict] | None = None,
    docs_by_patient: dict[str, list[dict]] | None = None,
    auth_fails: bool = False,
) -> ReadOnlyMedplumClient:
    patients = patients or {}
    docs_by_patient = docs_by_patient or {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            if auth_fails:
                return httpx.Response(401, json={"error": "invalid"})
            return httpx.Response(200, json={"code": "ok"})
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"access_token": "tok-api-test", "expires_in": 3600})
        if request.url.path.startswith("/fhir/R4/Patient/"):
            pid = request.url.path.rsplit("/", 1)[-1]
            if pid in patients:
                return httpx.Response(200, json=patients[pid])
            return httpx.Response(404, json={})
        if request.url.path.startswith("/fhir/R4/"):
            rtype = request.url.path.split("/fhir/R4/", 1)[1]
            subj = request.url.params.get("subject") or request.url.params.get("patient") or ""
            pid = subj.replace("Patient/", "")
            if rtype == "DocumentReference":
                items = docs_by_patient.get(pid, [])
            elif rtype == "Procedure":
                items = [{"resourceType": "Procedure", "id": "p1", "subject": {"reference": f"Patient/{pid}"}, "code": {"text": "Total Knee Replacement"}}]
            else:
                items = []
            return httpx.Response(200, json={"resourceType": "Bundle", "entry": [{"resource": r} for r in items]})
        return httpx.Response(404, json={})

    return ReadOnlyMedplumClient(
        settings=MedplumSettings(base="https://app.pattacare.com/fhir/R4", email="u@test", password="pw", project="PattaCare"),
        transport=httpx.MockTransport(handler),
    )


class TestDischargeQAChatAPI:
    def test_successful_patient_question(self, monkeypatch):
        medplum = _make_medplum(
            patients={PATIENT_A: {"resourceType": "Patient", "id": PATIENT_A}},
            docs_by_patient={
                PATIENT_A: [{
                    "resourceType": "DocumentReference",
                    "id": "doc-a",
                    "subject": {"reference": f"Patient/{PATIENT_A}"},
                    "status": "current",
                    "docStatus": "final",
                    "content": [{"attachment": {"data": _b64("Keep the knee bandage dry for 48 hours.")}}],
                }]
            },
        )
        app = _build_test_app(medplum)

        async def _fake_answer(self, req):
            return DischargeQAResponse(
                decision="answer",
                category="wound_care",
                reply_text="Keep the knee bandage dry for 48 hours.",
                source_reference="DocumentReference/doc-a",
                source_quote="Keep the knee bandage dry for 48 hours.",
                handoff_reason=None,
            )

        monkeypatch.setattr("customagents.discharge_qa.discharge_qa_agent.DischargeQAAgent.answer", _fake_answer)

        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "When can I wet my knee?", "session_id": "sess-1"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "answer"
        assert body["source_reference"] == "DocumentReference/doc-a"
        assert body["source_quote"] == "Keep the knee bandage dry for 48 hours."
        assert body["session_id"] == "sess-1"

    def test_emergency_escalation(self):
        medplum = _make_medplum(auth_fails=True)
        app = _build_test_app(medplum)
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "I have severe chest pain and cannot breathe."},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "escalate"
        assert body["source_quote"] is None

    def test_unsupported_question_returns_handoff(self):
        medplum = _make_medplum(
            patients={PATIENT_A: {"resourceType": "Patient", "id": PATIENT_A}},
            docs_by_patient={PATIENT_A: []},
        )
        app = _build_test_app(medplum)
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "Can I go skydiving next week?"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision"] == "handoff"
        assert body["handoff_reason"] == "not_in_instructions"

    def test_missing_patient_id_returns_400(self):
        app = _build_test_app(_make_medplum())
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"question": "When can I shower?"},
            )
        assert resp.status_code == 400

    def test_unauthorized_missing_token_returns_401(self):
        app = _build_test_app(_make_medplum())
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                json={"patient_id": PATIENT_A, "question": "When can I shower?"},
            )
        assert resp.status_code == 401

    def test_patient_not_found_returns_404(self):
        app = _build_test_app(_make_medplum(patients={}))
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "When can I shower?"},
            )
        assert resp.status_code == 404

    def test_medplum_authentication_failure_returns_503(self):
        app = _build_test_app(_make_medplum(auth_fails=True))
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "When can I shower?"},
            )
        assert resp.status_code == 503

    def test_agent_execution_failure_returns_500(self, monkeypatch):
        medplum = _make_medplum(
            patients={PATIENT_A: {"resourceType": "Patient", "id": PATIENT_A}},
            docs_by_patient={
                PATIENT_A: [{
                    "resourceType": "DocumentReference",
                    "id": "doc-a",
                    "status": "current",
                    "content": [{"attachment": {"data": _b64("Keep wound dry.")}}],
                }]
            },
        )
        app = _build_test_app(medplum)

        async def _boom(self, req):
            raise RuntimeError("unexpected agent crash")

        monkeypatch.setattr("customagents.discharge_qa.discharge_qa_agent.DischargeQAAgent.answer", _boom)

        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_A, "question": "When can I shower?"},
            )
        assert resp.status_code == 500
        assert "unexpected agent crash" not in resp.text

    def test_patient_isolation_enforced(self):
        app = _build_test_app(
            _make_medplum(),
            user_claims={
                "sub": "patient-user-a",
                "patient_id": PATIENT_A,
                "permissions": ["consultagent:chat"],
            },
        )
        with TestClient(app) as client:
            resp = client.post(
                "/api/agents/discharge-qa",
                headers={"Authorization": "Bearer test-token"},
                json={"patient_id": PATIENT_B, "question": "When can I shower?"},
            )
        assert resp.status_code == 403

"""Phase 3 — router retrieval orchestration + ContextManager storage."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from api.routers import clinical as clinical_router
from api.routers.schemas import ClinicalExtractionRequest
from config.config import Config
from customagents.sessionmanager import SessionManager
from customagents.reportagent.clinicalextraction import (
    ClinicalExtractionAgent,
    terminology_context_message,
)
from services.clinical_terminology import (
    RetrievedConcept,
    TerminologyResult,
    ValueSetTerminology,
)

VS = {"url": "https://c.test/vs/a", "use": "ServiceRequest.code", "description": "tests"}
VS2 = {"url": "https://c.test/vs/b", "use": "Observation.code", "description": "labs"}


def _ok_result():
    return TerminologyResult([
        ValueSetTerminology(
            url=VS["url"], use=VS["use"], description=VS["description"],
            status="ok", title="Orderable", total=1,
            concepts=[RetrievedConcept(system="http://loinc.org", code="C1",
                                       display="Concept 1", definition="d", synonyms=["s"])],
        )
    ])


def _fake_request(manager, config, token):
    state = types.SimpleNamespace(user={"sub": "u1"}, token=token)
    app = types.SimpleNamespace(
        state=types.SimpleNamespace(session_manager=manager, config=config)
    )
    return types.SimpleNamespace(state=state, app=app)


def _run(monkeypatch, data, token="tok-1", result=None, calls=None, sessions=None):
    async def fake_retrieve(value_sets, auth_token, config, request_id):
        if calls is not None:
            calls.append({"value_sets": value_sets, "token": auth_token,
                          "request_id": request_id})
        return _ok_result() if result is None else result

    monkeypatch.setattr(clinical_router, "retrieve_value_set_terminology", fake_retrieve)

    class FakeAgent:
        async def generate(self, soap_note=None, assessment_report=None):
            return {"conditions": [], "observations": [],
                    "medicationRequests": [], "serviceRequests": []}

    def fake_create(agent_type, config, session):
        if sessions is not None:
            sessions.append(session)
        return FakeAgent()

    monkeypatch.setattr(clinical_router.AgentFactory, "create", staticmethod(fake_create))

    manager = SessionManager()
    config = Config()
    return asyncio.run(clinical_router.generate_clinical_extraction(
        _fake_request(manager, config, token), data))


# 1
def test_retrieval_is_called_once_per_request(monkeypatch):
    calls = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={"s": "x"}, valueSets=[VS]), calls=calls)
    assert len(calls) == 1


# 2
def test_all_value_sets_passed_in_one_service_invocation(monkeypatch):
    calls = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS, VS2]), calls=calls)
    assert len(calls) == 1
    assert [v["url"] for v in calls[0]["value_sets"]] == [VS["url"], VS2["url"]]


# 3
def test_no_value_sets_skips_retrieval(monkeypatch):
    calls = []
    sessions = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={}), calls=calls, sessions=sessions)
    assert calls == []
    assert sessions[0].metadata["terminology"] == []


# 4 + 5
def test_terminology_stored_with_provenance(monkeypatch):
    sessions = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS]), sessions=sessions)
    stored = sessions[0].metadata["terminology"]
    entry = stored[0]
    assert entry["url"] == VS["url"]
    assert entry["use"] == VS["use"]
    assert entry["description"] == VS["description"]
    assert entry["status"] == "ok"
    assert entry["concepts"][0] == {
        "system": "http://loinc.org", "code": "C1", "display": "Concept 1",
        "definition": "d", "synonyms": ["s"]}


# 6
def test_partial_failure_preserves_successful_value_set(monkeypatch):
    sessions = []
    partial = TerminologyResult([
        ValueSetTerminology(url=VS["url"], use=VS["use"], description=VS["description"],
                            status="ok", concepts=[RetrievedConcept("sys", "C1", "One")]),
        ValueSetTerminology(url=VS2["url"], use=VS2["use"], description=VS2["description"],
                            status="error", error_kind="auth"),
    ])
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS, VS2]),
         result=partial, sessions=sessions)
    stored = sessions[0].metadata["terminology"]
    assert stored[0]["status"] == "ok" and len(stored[0]["concepts"]) == 1
    assert stored[1]["status"] == "error" and stored[1]["error_kind"] == "auth"


# 7 + 8
def test_complete_failure_preserves_error_and_no_fabricated_concepts(monkeypatch):
    sessions = []
    failed = TerminologyResult([
        ValueSetTerminology(url=VS["url"], use=VS["use"], description=VS["description"],
                            status="error", error_kind="connection"),
    ])
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS]),
         result=failed, sessions=sessions)
    entry = sessions[0].metadata["terminology"][0]
    assert entry["status"] == "error" and entry["error_kind"] == "connection"
    assert entry["concepts"] == []


# 12
def test_token_and_request_id_reach_the_service(monkeypatch):
    calls = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS]),
         token="secret-tok", calls=calls, sessions=[])
    assert calls[0]["token"] == "secret-tok"
    assert calls[0]["request_id"] and len(calls[0]["request_id"]) == 32


# 11
def test_separate_requests_do_not_share_terminology(monkeypatch):
    sessions = []
    _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS]), sessions=sessions)
    _run(monkeypatch, ClinicalExtractionRequest(soap={}), sessions=sessions)
    assert sessions[0] is not sessions[1]
    assert sessions[0].metadata["terminology"] and not sessions[1].metadata["terminology"]


# 13
def test_response_shape_unchanged(monkeypatch):
    response = _run(monkeypatch, ClinicalExtractionRequest(soap={}, valueSets=[VS]))
    assert response.conditions == [] and response.serviceRequests == []


# 9 + 10 — agent accepts the terminology message after clear()
def test_generate_adds_soap_then_terminology_after_clear():
    agent = ClinicalExtractionAgent(Config())
    calls: list = []

    class CM:
        def clear(self):
            calls.append(("clear",))

        def set_system_prompt(self, prompt):
            calls.append(("sys", prompt))

        def add_user_message(self, message):
            calls.append(("user", message))

    terminology = [{"url": VS["url"], "use": VS["use"], "description": VS["description"],
                    "status": "ok", "concepts": [{"code": "C1"}]}]
    session = types.SimpleNamespace(
        context_manager=CM(),
        metadata={"terminology": terminology},
        start_mlflow_run=lambda *a, **k: None,
        end_mlflow_run=lambda *a, **k: None,
    )
    agent.session = session

    async def loop():
        yield types.SimpleNamespace(
            type=__import__("agent.events", fromlist=["AgentEventType"]).AgentEventType.TEXT_COMPLETE,
            data={"content": json.dumps({"conditions": [], "observations": [],
                                         "medicationRequests": [], "serviceRequests": []})},
        )

    agent._agentic_loop = loop
    result = asyncio.run(agent.generate(soap_note={"subjective": {"x": "y"}},
                                        assessment_report={"assessment": "a"}))

    assert "error" not in result
    assert calls[0] == ("clear",), "clear must happen before anything is added"
    user_messages = [c[1] for c in calls if c[0] == "user"]
    assert len(user_messages) == 2
    soap_doc = json.loads(user_messages[0])
    assert soap_doc["soap"] == {"subjective": {"x": "y"}}
    assert soap_doc["assessment"] == {"assessment": "a"}
    assert user_messages[1] == terminology_context_message(terminology)
    assert VS["url"] in user_messages[1]


def test_terminology_message_is_structured_and_marks_failures():
    message = terminology_context_message([
        {"url": VS["url"], "status": "ok", "concepts": [{"code": "C1"}]},
        {"url": VS2["url"], "status": "error", "error_kind": "auth", "concepts": []},
    ])
    payload = json.loads(message.split("\n", 1)[1])
    assert payload["clinic_terminology"][0]["concepts"][0]["code"] == "C1"
    assert payload["clinic_terminology"][1]["status"] == "error"
    assert "must not be guessed" in message


def test_router_raises_http_500_on_agent_error(monkeypatch):
    from fastapi import HTTPException

    class FailingAgent:
        async def generate(self, soap_note=None, assessment_report=None):
            return {"error": "JSON_PARSING_FAILED"}

    monkeypatch.setattr(
        clinical_router.AgentFactory, "create",
        staticmethod(lambda agent_type, config, session: FailingAgent()),
    )
    manager = SessionManager()
    config = Config()
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(clinical_router.generate_clinical_extraction(
            _fake_request(manager, config, "tok"),
            ClinicalExtractionRequest(soap={"s": "x"}),
        ))
    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "JSON_PARSING_FAILED"

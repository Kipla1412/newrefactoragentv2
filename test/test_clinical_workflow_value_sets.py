"""Consultation workflow — ValueSets, per-request Session isolation, and error handling."""

from __future__ import annotations

import asyncio
import types

import pytest
from fastapi import HTTPException

from agent.events import AgentType
from api.routers import workflow as workflow_router
from api.routers.schemas import ConsultationWorkflowRequest
from config.config import Config
from customagents.sessionmanager import SessionManager
from services.clinical_terminology import (
    RetrievedConcept,
    TerminologyResult,
    ValueSetTerminology,
)

VS = {
    "url": "https://hms.drgodly.com/fhir/ValueSet/kumaran-orderable-services",
    "use": "ServiceRequest.code",
    "description": "Orderable laboratory services",
}


def _fake_request(manager, config, token):
    state = types.SimpleNamespace(user={"sub": "u1"}, token=token)
    app = types.SimpleNamespace(
        state=types.SimpleNamespace(session_manager=manager, config=config)
    )
    return types.SimpleNamespace(state=state, app=app)


def test_workflow_request_backward_compatible_and_accepts_value_sets():
    plain = ConsultationWorkflowRequest(conversation=["Doctor: Hi"])
    assert plain.value_sets == []

    with_vs = ConsultationWorkflowRequest(conversation=["Doctor: Hi"], valueSets=[VS])
    assert len(with_vs.value_sets) == 1
    assert with_vs.value_sets[0].url == VS["url"]


def test_workflow_isolates_sessions_and_retrieves_terminology_once(monkeypatch):
    calls = []
    captured_sessions = []

    async def fake_retrieve(value_sets, auth_token, config, request_id):
        calls.append({"value_sets": value_sets, "token": auth_token, "request_id": request_id})
        return TerminologyResult([
            ValueSetTerminology(
                url=VS["url"], use=VS["use"], description=VS["description"],
                status="ok", total=1,
                concepts=[RetrievedConcept(system="http://loinc.org", code="57021-8", display="CBC")],
            )
        ])

    monkeypatch.setattr(workflow_router, "retrieve_value_set_terminology", fake_retrieve)

    class FakeSOAP:
        async def generate(self, conversation):
            return {"subjective": {"chief_complaint": "Fever"}}

    class FakeAssessment:
        async def generate(self, conversation):
            return {"clinical_overview": "Mild"}

    class FakeClinical:
        async def generate(self, soap_note=None, assessment_report=None):
            return {
                "conditions": [],
                "observations": [],
                "medicationRequests": [],
                "serviceRequests": [{
                    "display": "CBC with auto differential",
                    "terminologySystem": "LOINC",
                    "code": "57021-8",
                    "system": "http://loinc.org",
                    "valueSetUrl": VS["url"],
                    "validationStatus": "valid",
                }],
            }

    def fake_create(agent_type, config, session):
        captured_sessions.append((agent_type, session))
        if agent_type == AgentType.SOAP:
            return FakeSOAP()
        if agent_type == AgentType.ASSESSMENT:
            return FakeAssessment()
        return FakeClinical()

    monkeypatch.setattr(workflow_router.AgentFactory, "create", staticmethod(fake_create))

    manager = SessionManager()
    config = Config()

    res1 = asyncio.run(workflow_router.consultation_workflow(
        _fake_request(manager, config, "tok-1"),
        ConsultationWorkflowRequest(conversation=["Doctor: Hi"], valueSets=[VS]),
    ))
    res2 = asyncio.run(workflow_router.consultation_workflow(
        _fake_request(manager, config, "tok-2"),
        ConsultationWorkflowRequest(conversation=["Doctor: Hello"]),
    ))

    assert len(calls) == 1
    assert calls[0]["token"] == "tok-1"
    assert res1["clinicalExtraction"]["serviceRequests"][0]["code"] == "57021-8"
    assert res2["clinicalExtraction"]["serviceRequests"][0]["code"] == "57021-8"

    s1 = captured_sessions[2][1]
    s2 = captured_sessions[5][1]
    assert s1 is not s2
    assert s1.auth_token == "tok-1"
    assert s2.auth_token == "tok-2"
    assert len(s1.metadata["terminology"]) == 1
    assert s2.metadata["terminology"] == []


def test_workflow_raises_http_500_on_clinical_error(monkeypatch):
    class FakeSOAP:
        async def generate(self, conversation):
            return {}

    class FakeAssessment:
        async def generate(self, conversation):
            return {}

    class FailingClinical:
        async def generate(self, soap_note=None, assessment_report=None):
            return {"error": "JSON_PARSING_FAILED"}

    def fake_create(agent_type, config, session):
        if agent_type == AgentType.SOAP:
            return FakeSOAP()
        if agent_type == AgentType.ASSESSMENT:
            return FakeAssessment()
        return FailingClinical()

    monkeypatch.setattr(workflow_router.AgentFactory, "create", staticmethod(fake_create))

    manager = SessionManager()
    config = Config()
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(workflow_router.consultation_workflow(
            _fake_request(manager, config, "tok"),
            ConsultationWorkflowRequest(conversation=["Doctor: Hi"]),
        ))
    assert exc_info.value.status_code == 500
    assert "JSON_PARSING_FAILED" in exc_info.value.detail

"""Phase 1 — ValueSet request support and per-request Session isolation."""

from __future__ import annotations

import asyncio
import types

import pytest
from pydantic import ValidationError

from api.routers import clinical as clinical_router
from api.routers.schemas import ClinicalExtractionRequest, ValueSetRef
from config.config import Config
from customagents.sessionmanager import SessionManager

VS = {
    "url": "https://clinic.example/fhir/ValueSet/orderable-services",
    "use": "ServiceRequest.code",
    "description": "Tests and scans the clinic can order",
}


def test_request_without_value_sets_stays_valid():
    request = ClinicalExtractionRequest(soap={"subjective": {}})
    assert request.value_sets == []
    assert request.assessment is None


def test_multiple_value_sets_parsed_from_json_alias():
    request = ClinicalExtractionRequest(
        soap={},
        valueSets=[
            VS,
            {"url": "https://clinic.example/fhir/ValueSet/pathology",
             "use": "Observation.code", "description": "Pathology tests"},
        ],
    )
    assert len(request.value_sets) == 2
    assert request.value_sets[0].url == VS["url"]
    assert request.value_sets[1].use == "Observation.code"


def test_field_name_also_accepted():
    request = ClinicalExtractionRequest(soap={}, value_sets=[VS])
    assert request.value_sets[0].description == VS["description"]


@pytest.mark.parametrize("field", ["url", "use", "description"])
def test_empty_required_value_set_fields_are_rejected(field):
    bad = dict(VS)
    bad[field] = ""
    with pytest.raises(ValidationError):
        ValueSetRef(**bad)


def test_missing_required_value_set_field_is_rejected():
    with pytest.raises(ValidationError):
        ValueSetRef(url=VS["url"], use=VS["use"])


# --------------------------------------------------------------------------- #
# Session isolation
# --------------------------------------------------------------------------- #


def _run(coro):
    return asyncio.run(coro)


def test_each_session_id_yields_a_distinct_session():
    manager = SessionManager()
    config = Config()

    async def scenario():
        first = await manager.get_session("u1", config, session_id="req-a")
        second = await manager.get_session("u1", config, session_id="req-b")
        assert first is not second
        assert first.tool_registry is not second.tool_registry
        return first, second

    _run(scenario())


def test_token_and_metadata_are_isolated():
    manager = SessionManager()
    config = Config()

    async def scenario():
        a = await manager.get_session("u1", config, session_id="req-a")
        b = await manager.get_session("u1", config, session_id="req-b")
        a.auth_token, b.auth_token = "token-a", "token-b"
        a.metadata["value_sets"] = [VS]
        b.metadata["value_sets"] = []
        assert a.auth_token != b.auth_token
        assert a.metadata["value_sets"] and not b.metadata["value_sets"]

    _run(scenario())


def test_concurrent_requests_do_not_share_sessions():
    manager = SessionManager()
    config = Config()

    async def scenario():
        async def one(session_id, token):
            session = await manager.get_session("u1", config, session_id=session_id)
            session.auth_token = token
            await asyncio.sleep(0)
            return session

        first, second = await asyncio.gather(one("req-1", "tok-1"), one("req-2", "tok-2"))
        assert first is not second
        assert first.auth_token == "tok-1"
        assert second.auth_token == "tok-2"

    _run(scenario())


# --------------------------------------------------------------------------- #
# Router: unique session, token and metadata propagation
# --------------------------------------------------------------------------- #


def _fake_request(manager, config, token):
    state = types.SimpleNamespace(user={"sub": "u1"}, token=token)
    app = types.SimpleNamespace(
        state=types.SimpleNamespace(session_manager=manager, config=config)
    )
    return types.SimpleNamespace(state=state, app=app)


def test_router_isolates_sessions_and_propagates_token_and_metadata(monkeypatch):
    captured = []

    class FakeAgent:
        async def generate(self, soap_note=None, assessment_report=None):
            return {"conditions": [], "observations": [],
                    "medicationRequests": [], "serviceRequests": []}

    def fake_create(agent_type, config, session):
        captured.append(session)
        return FakeAgent()

    monkeypatch.setattr(clinical_router.AgentFactory, "create", staticmethod(fake_create))

    manager = SessionManager()
    config = Config()
    data = ClinicalExtractionRequest(soap={"s": "x"}, valueSets=[VS])

    async def scenario():
        first = await clinical_router.generate_clinical_extraction(
            _fake_request(manager, config, "tok-1"), data)
        second = await clinical_router.generate_clinical_extraction(
            _fake_request(manager, config, "tok-2"), data)
        return first, second

    _run(scenario())

    assert len(captured) == 2
    a, b = captured
    assert a is not b, "concurrent requests must not share a Session"
    assert a.auth_token == "tok-1"
    assert b.auth_token == "tok-2"
    assert a.metadata["value_sets"] == [VS]
    assert b.metadata["value_sets"] == [VS]
    assert a.metadata["request_id"] != b.metadata["request_id"]


def test_router_response_shape_unchanged(monkeypatch):
    class FakeAgent:
        async def generate(self, soap_note=None, assessment_report=None):
            return {"conditions": [], "observations": [],
                    "medicationRequests": [], "serviceRequests": []}

    monkeypatch.setattr(
        clinical_router.AgentFactory, "create",
        staticmethod(lambda agent_type, config, session: FakeAgent()),
    )
    manager = SessionManager()
    config = Config()
    response = _run(clinical_router.generate_clinical_extraction(
        _fake_request(manager, config, "tok"), ClinicalExtractionRequest(soap={})))
    assert response.conditions == []
    assert response.serviceRequests == []

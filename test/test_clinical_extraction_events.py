"""Agent error events must not be swallowed as EMPTY_MODEL_OUTPUT."""

from __future__ import annotations

import asyncio
import json
import types

from agent.events import AgentEventType
from config.config import Config
from customagents.reportagent import clinicalextraction as ce_module
from customagents.reportagent.clinicalextraction import ClinicalExtractionAgent


class _CM:
    def clear(self): pass
    def set_system_prompt(self, prompt): pass
    def add_user_message(self, message): pass


def _agent(events, monkeypatch):
    monkeypatch.setattr(ce_module, "validate_clinical_extraction", lambda parsed, term: parsed)
    agent = ClinicalExtractionAgent(Config())
    agent.session = types.SimpleNamespace(
        context_manager=_CM(),
        metadata={},
        start_mlflow_run=lambda *a, **k: None,
        end_mlflow_run=lambda *a, **k: None,
    )

    async def loop():
        for event in events:
            yield event

    agent._agentic_loop = loop
    return agent


def test_error_event_produces_meaningful_error(monkeypatch):
    events = [types.SimpleNamespace(
        type=AgentEventType.AGENT_ERROR,
        data={"error": "litellm.Timeout: Ollama request timed out", "details": {}},
    )]
    result = asyncio.run(_agent(events, monkeypatch).generate(soap_note={"s": "x"}))
    assert "error" in result
    assert result["error"] != "EMPTY_MODEL_OUTPUT"
    assert "Clinical extraction failed:" in result["error"]
    assert "timed out" in result["error"]


def test_empty_stream_without_error_keeps_empty_output(monkeypatch):
    result = asyncio.run(_agent([], monkeypatch).generate(soap_note={"s": "x"}))
    assert result == {"error": "EMPTY_MODEL_OUTPUT"}


def test_text_complete_success_unchanged(monkeypatch):
    payload = {"conditions": [], "observations": [],
               "medicationRequests": [], "serviceRequests": []}
    events = [types.SimpleNamespace(
        type=AgentEventType.TEXT_COMPLETE,
        data={"content": json.dumps(payload)},
    )]
    result = asyncio.run(_agent(events, monkeypatch).generate(soap_note={"s": "x"}))
    assert result == payload
    assert "error" not in result

"""Opt-in live test: an unmatched ordered service survives extraction.

Skipped unless ``ENDO_RUN_LIVE_EXTRACTION=1``. Uses synthetic clinical data
only — no real patient information. Calls the real configured LLM through
``ClinicalExtractionAgent.generate``; nothing about the LLM call is mocked.

Run:
    ENDO_RUN_LIVE_EXTRACTION=1 uv run pytest test/test_clinical_extraction_live_prompt.py -q -s
"""

from __future__ import annotations

import asyncio
import os

import pytest

from config.config import Config
from customagents.reportagent import clinicalextraction as ce_module
from agent.events import AgentType
from customagents.factory import AgentFactory
from customagents.sessionmanager import SessionManager
from services.clinical_terminology.validation import validate_clinical_extraction as real_validate

ENABLED = os.environ.get("ENDO_RUN_LIVE_EXTRACTION") == "1"

pytestmark = pytest.mark.skipif(
    not ENABLED,
    reason="opt-in live LLM test; set ENDO_RUN_LIVE_EXTRACTION=1 to run",
)

# --- synthetic data (no patient information) -------------------------------

SYNTHETIC_SOAP = {
    "subjective": {"chief_complaint": "Synthetic test case"},
    "objective": {"physical_examination": ["Synthetic exam finding"]},
    "assessment": {"primary_diagnosis": "Synthetic condition"},
    "plan": {
        "investigations": [
            "Serum amylase",
            "Alanine aminotransferase",
            "Whole exome sequencing",
        ],
        "medications": ["Synthetic medicine 10 mg once daily for 5 days"],
    },
}

SYNTHETIC_ASSESSMENT = {
    "clinical_overview": "Synthetic overview for prompt verification.",
    "differential_diagnosis": [],
    "diagnostic_plan": {
        "laboratory_tests": [
            {"test": "Serum amylase", "purpose": "Synthetic purpose"},
            {"test": "Alanine aminotransferase", "purpose": "Synthetic purpose"},
            {"test": "Whole exome sequencing", "purpose": "Synthetic purpose"},
        ],
        "imaging": [],
    },
    "treatment_plan": [],
    "procedures": "",
    "risk_level": "low",
    "red_flags": [],
}

#: Terminology for the two matched investigations only — deliberately NO exome.
SYNTHETIC_TERMINOLOGY = [
    {
        "url": "https://example.test/fhir/ValueSet/synthetic-orderable-services",
        "title": "Synthetic orderable services",
        "use": "ServiceRequest.code",
        "description": "Synthetic terminology for live prompt verification",
        "status": "ok",
        "error_kind": None,
        "total": 2,
        "concepts": [
            {"system": "http://loinc.org", "code": "1798-8",
             "display": "Amylase synthetic concept", "definition": "Synthetic definition",
             "synonyms": ["Serum amylase"]},
            {"system": "http://loinc.org", "code": "1742-6",
             "display": "Alanine aminotransferase synthetic concept",
             "definition": "Synthetic definition", "synonyms": ["Alanine aminotransferase"]},
        ],
    }
]


def _matches(entries: list[dict], needle: str) -> list[dict]:
    needle = needle.lower()
    return [e for e in entries if needle in str(e.get("display", "")).lower()]


def test_unmatched_ordered_service_is_preserved_without_codes():
    config = Config()
    captured: dict = {}

    def spying_validate(parsed, terminology):
        captured["pre_validation_service_requests"] = list(parsed.get("serviceRequests") or [])
        validated = real_validate(parsed, terminology)
        captured["post_validation_service_requests"] = list(
            (validated or {}).get("serviceRequests") or []
        )
        return validated

    async def scenario():
        manager = SessionManager()
        session = await manager.get_session(
            "live-test-user", config, session_id="live-prompt-test"
        )
        if not session.context_manager:
            await session.initialize()
        session.metadata["terminology"] = SYNTHETIC_TERMINOLOGY
        session.metadata["value_sets"] = [
            {"url": SYNTHETIC_TERMINOLOGY[0]["url"],
             "use": SYNTHETIC_TERMINOLOGY[0]["use"],
             "description": SYNTHETIC_TERMINOLOGY[0]["description"]}
        ]
        agent = AgentFactory.create(AgentType.CLINICAL_EXTRACTION, config, session)
        # Resolved through agents.yaml (clinical_model), not the raw Config default.
        resolved = agent.config.default_litellm_model
        print(f"[LIVE] resolved primary model: {resolved}")
        assert resolved.startswith("openai/"), f"expected OpenAI primary, got {resolved}"
        ce_module.validate_clinical_extraction = spying_validate
        try:
            return await agent.generate(
                soap_note=SYNTHETIC_SOAP, assessment_report=SYNTHETIC_ASSESSMENT
            )
        finally:
            ce_module.validate_clinical_extraction = real_validate

    result = asyncio.run(scenario())
    assert "error" not in result, result.get("error")
    print(f"[LIVE] pre-validation serviceRequests: {len(captured['pre_validation_service_requests'])}")
    print(f"[LIVE] post-validation serviceRequests: {len(captured['post_validation_service_requests'])}")

    for stage in ("pre_validation_service_requests", "post_validation_service_requests"):
        entries = captured[stage]
        exome = _matches(entries, "exome")
        assert len(exome) == 1, f"{stage}: exome must appear exactly once, got {len(exome)}"
        assert "whole exome sequencing" in exome[0]["display"].lower()
        assert exome[0].get("code") is None
        assert exome[0].get("system") is None
        assert exome[0].get("valueSetUrl") is None

    entries = captured["post_validation_service_requests"]
    amylase = _matches(entries, "amylase")
    alt = [e for e in entries if "aminotransferase" in str(e.get("display", "")).lower()
           or "alanine" in str(e.get("display", "")).lower()]
    assert len(amylase) == 1, "duplicate source entries must not duplicate amylase"
    assert len(alt) == 1, "duplicate source entries must not duplicate ALT"
    assert amylase[0].get("code") == "1798-8"
    assert alt[0].get("code") == "1742-6"
    assert amylase[0].get("system") == "http://loinc.org"
    assert alt[0].get("system") == "http://loinc.org"

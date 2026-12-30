"""Phase 4 — deterministic clinical terminology validation and schema tests."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from agent.events import AgentEventType
from api.routers.schemas import (
    ClinicalCondition,
    ClinicalExtractionResponse,
    ClinicalObservation,
    MedicationRequest,
    ServiceRequest,
)
from config.config import Config
from customagents.reportagent.clinicalextraction import ClinicalExtractionAgent
from customagents.reportagent.clinicalprompt import CLINICAL_EXTRACTION_PROMPT
from services.clinical_terminology.validation import (
    FHIR_USE_TO_CATEGORY,
    validate_clinical_extraction,
)

VS_SERVICES = "https://hms.drgodly.com/fhir/ValueSet/kumaran-orderable-services"
VS_SERVICES_ALT = "https://hms.drgodly.com/fhir/ValueSet/kumaran-pathology-tests"
VS_CONDITIONS = "https://hms.drgodly.com/fhir/ValueSet/conditions"
VS_OBS = "https://hms.drgodly.com/fhir/ValueSet/observations"
VS_MEDS = "https://hms.drgodly.com/fhir/ValueSet/meds"

LOINC = "http://loinc.org"
SNOMED = "http://snomed.info/sct"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"


def _vs(url: str, use: str, concepts: list[dict], *, status: str = "ok",
        error_kind: str | None = None, total: int | None = None, **extra) -> dict:
    entry = {
        "url": url,
        "title": "Test ValueSet",
        "use": use,
        "description": "Test",
        "status": status,
        "error_kind": error_kind,
        "total": len(concepts) if total is None else total,
        "concepts": concepts,
    }
    entry.update(extra)
    return entry


def _concept(code: str, system: str, display: str) -> dict:
    return {"code": code, "system": system, "display": display, "definition": None, "synonyms": []}


def test_exact_use_path_mapping():
    assert FHIR_USE_TO_CATEGORY == {
        "Condition.code": "conditions",
        "Observation.code": "observations",
        "ServiceRequest.code": "serviceRequests",
    }


def test_valid_exact_code_system_pairs_across_mapped_categories():
    terminology = [
        _vs(VS_CONDITIONS, "Condition.code", [_concept("54150009", SNOMED, "Upper respiratory infection")]),
        _vs(VS_OBS, "Observation.code", [_concept("8310-5", LOINC, "Body temperature")]),
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic function 2000 panel")]),
    ]
    extraction = {
        "conditions": [{
            "display": "Upper Respiratory Tract Infection",
            "terminologySystem": "SNOMED",
            "code": "54150009",
            "system": SNOMED,
        }],
        "observations": [{
            "display": "Temperature",
            "terminologySystem": "LOINC",
            "value": "101.2",
            "unit": "F",
            "code": "8310-5",
            "system": LOINC,
        }],
        "medicationRequests": [],
        "serviceRequests": [{
            "display": "Liver function test",
            "terminologySystem": "LOINC",
            "code": "24325-3",
            "system": LOINC,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)

    assert result["conditions"][0]["code"] == "54150009"
    assert result["conditions"][0]["system"] == SNOMED
    assert result["conditions"][0]["valueSetUrl"] == VS_CONDITIONS
    assert result["conditions"][0]["validationStatus"] == "valid"

    obs = result["observations"][0]
    assert obs["code"] == "8310-5"
    assert obs["system"] == LOINC
    assert obs["valueSetUrl"] == VS_OBS
    assert obs["validationStatus"] == "valid"
    assert obs["display"] == "Temperature"
    assert obs["value"] == "101.2"
    assert obs["unit"] == "F"

    sr = result["serviceRequests"][0]
    assert sr["code"] == "24325-3"
    assert sr["system"] == LOINC
    assert sr["valueSetUrl"] == VS_SERVICES
    assert sr["validationStatus"] == "valid"
    assert sr["display"] == "Liver function test"


def test_wrong_system_uri_is_invalid_and_cleared():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
    ]
    extraction = {
        "serviceRequests": [{
            "display": "Liver function test",
            "terminologySystem": "LOINC",
            "code": "24325-3",
            "system": SNOMED,
            "valueSetUrl": VS_SERVICES,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)
    item = result["serviceRequests"][0]

    assert item["display"] == "Liver function test"
    assert item["terminologySystem"] == "LOINC"
    assert item["code"] is None
    assert item["system"] is None
    assert item["valueSetUrl"] is None
    assert item["validationStatus"] == "invalid"


def test_hallucinated_code_is_invalid_and_cleared():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
    ]
    extraction = {
        "serviceRequests": [{
            "display": "Complete Blood Count",
            "terminologySystem": "LOINC",
            "code": "99999-9",
            "system": LOINC,
            "valueSetUrl": VS_SERVICES,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)
    item = result["serviceRequests"][0]

    assert item["display"] == "Complete Blood Count"
    assert item["code"] is None
    assert item["system"] is None
    assert item["valueSetUrl"] is None
    assert item["validationStatus"] == "invalid"


def test_no_fuzzy_matching_for_code_or_system():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
    ]
    extraction = {
        "serviceRequests": [
            {"display": "LFT", "terminologySystem": "LOINC", "code": "243253", "system": LOINC},
            {"display": "LFT", "terminologySystem": "LOINC", "code": "24325-3", "system": "HTTP://LOINC.ORG"},
        ],
    }

    result = validate_clinical_extraction(extraction, terminology)
    for item in result["serviceRequests"]:
        assert item["code"] is None
        assert item["system"] is None
        assert item["validationStatus"] == "invalid"


def test_unknown_use_path_is_ignored():
    terminology = [
        _vs("https://hms.drgodly.com/fhir/ValueSet/custom", "Encounter.reasonCode",
            [_concept("E11", SNOMED, "Type 2 diabetes")]),
    ]
    extraction = {
        "conditions": [{
            "display": "Type 2 diabetes",
            "terminologySystem": "SNOMED",
            "code": "E11",
            "system": SNOMED,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)
    item = result["conditions"][0]

    assert item["display"] == "Type 2 diabetes"
    assert item["code"] is None
    assert item["system"] is None
    assert item["valueSetUrl"] is None
    assert item["validationStatus"] == "unchecked"


def test_cross_category_code_is_rejected():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
        _vs(VS_OBS, "Observation.code", [_concept("8310-5", LOINC, "Body temperature")]),
    ]
    extraction = {
        "observations": [{
            "display": "Hepatic panel",
            "terminologySystem": "LOINC",
            "code": "24325-3",
            "system": LOINC,
            "valueSetUrl": VS_SERVICES,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)
    item = result["observations"][0]

    assert item["code"] is None
    assert item["system"] is None
    assert item["valueSetUrl"] is None
    assert item["validationStatus"] == "invalid"


def test_multiple_applicable_value_sets_provenance_unique_and_ambiguous():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [
            _concept("24325-3", LOINC, "Hepatic panel"),
            _concept("58410-2", LOINC, "CBC panel"),
        ]),
        _vs(VS_SERVICES_ALT, "ServiceRequest.code", [
            _concept("24325-3", LOINC, "Hepatic panel"),
        ]),
    ]
    extraction = {
        "serviceRequests": [
            {
                "display": "CBC",
                "terminologySystem": "LOINC",
                "code": "58410-2",
                "system": LOINC,
                "valueSetUrl": "https://wrong.example/vs",
            },
            {
                "display": "LFT",
                "terminologySystem": "LOINC",
                "code": "24325-3",
                "system": LOINC,
                "valueSetUrl": VS_SERVICES,
            },
        ],
    }

    result = validate_clinical_extraction(extraction, terminology)
    cbc, lft = result["serviceRequests"]

    assert cbc["validationStatus"] == "valid"
    assert cbc["valueSetUrl"] == VS_SERVICES

    # Present in both authorized ValueSets -> ambiguous provenance must be None.
    assert lft["validationStatus"] == "valid"
    assert lft["code"] == "24325-3"
    assert lft["system"] == LOINC
    assert lft["valueSetUrl"] is None


def test_missing_value_set_leaves_recommendations_unchecked_and_uncoded():
    extraction = {
        "conditions": [{
            "display": "URTI",
            "terminologySystem": "SNOMED",
            "code": "54150009",
            "system": SNOMED,
        }],
        "serviceRequests": [{
            "display": "CBC",
            "terminologySystem": "LOINC",
        }],
    }

    result = validate_clinical_extraction(extraction, [])

    cond = result["conditions"][0]
    assert cond["display"] == "URTI"
    assert cond["code"] is None
    assert cond["system"] is None
    assert cond["valueSetUrl"] is None
    assert cond["validationStatus"] == "unchecked"

    sr = result["serviceRequests"][0]
    assert sr["display"] == "CBC"
    assert sr["code"] is None
    assert sr["system"] is None
    assert sr["validationStatus"] == "unchecked"


def test_retrieval_failure_does_not_classify_missing_concept_as_invalid():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [], status="error", error_kind="connection", total=0),
    ]
    extraction = {
        "serviceRequests": [{
            "display": "CBC",
            "terminologySystem": "LOINC",
            "code": "58410-2",
            "system": LOINC,
            "valueSetUrl": VS_SERVICES,
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)
    item = result["serviceRequests"][0]

    assert item["display"] == "CBC"
    assert item["code"] is None
    assert item["system"] is None
    assert item["valueSetUrl"] is None
    assert item["validationStatus"] == "unchecked"


@pytest.mark.parametrize("incomplete_vs", [
    _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")], total=50),
    _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")], total=1, truncated=True),
    _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")], total=1, complete=False),
])
def test_incomplete_or_truncated_retrieval_never_authorizes_or_invalidates(incomplete_vs):
    extraction = {
        "serviceRequests": [
            {
                "display": "Hepatic panel",
                "terminologySystem": "LOINC",
                "code": "24325-3",
                "system": LOINC,
            },
            {
                "display": "CBC",
                "terminologySystem": "LOINC",
                "code": "58410-2",
                "system": LOINC,
            },
        ],
    }

    result = validate_clinical_extraction(extraction, [incomplete_vs])
    for item in result["serviceRequests"]:
        assert item["code"] is None
        assert item["system"] is None
        assert item["valueSetUrl"] is None
        assert item["validationStatus"] == "unchecked"


def test_partial_failure_still_validates_complete_value_set_matches_without_invalidating_misses():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
        _vs(VS_SERVICES_ALT, "ServiceRequest.code", [], status="error", error_kind="timeout", total=0),
    ]
    extraction = {
        "serviceRequests": [
            {"display": "LFT", "terminologySystem": "LOINC", "code": "24325-3", "system": LOINC},
            {"display": "CBC", "terminologySystem": "LOINC", "code": "58410-2", "system": LOINC},
        ],
    }

    result = validate_clinical_extraction(extraction, terminology)
    lft, cbc = result["serviceRequests"]

    assert lft["validationStatus"] == "valid"
    assert lft["code"] == "24325-3"
    assert lft["valueSetUrl"] == VS_SERVICES

    assert cbc["code"] is None
    assert cbc["validationStatus"] == "unchecked"


def test_preserves_display_and_clinical_fields_and_medication_remains_unchecked():
    terminology = [
        _vs(VS_MEDS, "MedicationRequest.medication[x]", [_concept("723", RXNORM, "Amoxicillin")]),
        _vs(VS_OBS, "Observation.code", [_concept("8310-5", LOINC, "Body temperature")]),
    ]
    extraction = {
        "observations": [{
            "display": "Temperature",
            "terminologySystem": "LOINC",
            "value": "101.2",
            "unit": "F",
            "code": "WRONG",
            "system": LOINC,
        }],
        "medicationRequests": [{
            "display": "Amoxicillin",
            "terminologySystem": "RXNORM",
            "dose": "500 mg",
            "frequency": "Three times daily",
            "duration": "7 days",
            "route": "oral",
            "code": "723",
            "system": RXNORM,
            "valueSetUrl": VS_MEDS,
            "validationStatus": "valid",
        }],
    }

    result = validate_clinical_extraction(extraction, terminology)

    obs = result["observations"][0]
    assert obs["display"] == "Temperature"
    assert obs["terminologySystem"] == "LOINC"
    assert obs["value"] == "101.2"
    assert obs["unit"] == "F"
    assert obs["code"] is None
    assert obs["validationStatus"] == "invalid"

    med = result["medicationRequests"][0]
    assert med["display"] == "Amoxicillin"
    assert med["terminologySystem"] == "RXNORM"
    assert med["dose"] == "500 mg"
    assert med["frequency"] == "Three times daily"
    assert med["duration"] == "7 days"
    assert med["route"] == "oral"
    assert med["code"] is None
    assert med["system"] is None
    assert med["valueSetUrl"] is None
    assert med["validationStatus"] == "unchecked"


def test_llm_supplied_validation_status_is_ignored():
    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
    ]
    extraction = {
        "serviceRequests": [
            {
                "display": "LFT",
                "terminologySystem": "LOINC",
                "code": "24325-3",
                "system": LOINC,
                "validationStatus": "invalid",
            },
            {
                "display": "Fake test",
                "terminologySystem": "LOINC",
                "code": "0000-0",
                "system": LOINC,
                "validationStatus": "valid",
            },
            {
                "display": "Plain test",
                "terminologySystem": "LOINC",
                "validationStatus": "valid",
            },
        ],
    }

    result = validate_clinical_extraction(extraction, terminology)
    valid_item, invalid_item, plain_item = result["serviceRequests"]

    assert valid_item["validationStatus"] == "valid"
    assert invalid_item["validationStatus"] == "invalid"
    assert invalid_item["code"] is None
    assert plain_item["validationStatus"] == "unchecked"


def test_schema_backward_compatibility_and_serialization():
    cond = ClinicalCondition(display="URTI", terminologySystem="SNOMED")
    assert cond.code is None
    assert cond.system is None
    assert cond.valueSetUrl is None
    assert cond.validationStatus == "unchecked"

    obs = ClinicalObservation(display="Temperature", terminologySystem="LOINC", value="101.2", unit="F")
    med = MedicationRequest(display="Amoxicillin", terminologySystem="RXNORM", dose="500 mg")
    sr = ServiceRequest(
        display="Hepatic panel",
        terminologySystem="LOINC",
        code="24325-3",
        system=LOINC,
        valueSetUrl=VS_SERVICES,
        validationStatus="valid",
    )
    resp = ClinicalExtractionResponse(
        conditions=[cond],
        observations=[obs],
        medicationRequests=[med],
        serviceRequests=[sr],
    )
    dumped = resp.model_dump()
    assert dumped["serviceRequests"][0]["code"] == "24325-3"
    assert dumped["serviceRequests"][0]["system"] == LOINC
    assert dumped["serviceRequests"][0]["valueSetUrl"] == VS_SERVICES
    assert dumped["serviceRequests"][0]["validationStatus"] == "valid"
    assert dumped["medicationRequests"][0]["validationStatus"] == "unchecked"


def test_agent_generate_validates_parsed_output_and_normalizes_null_sections():
    agent = ClinicalExtractionAgent(Config())

    class CM:
        def clear(self): pass
        def set_system_prompt(self, prompt): pass
        def add_user_message(self, message): pass

    terminology = [
        _vs(VS_SERVICES, "ServiceRequest.code", [_concept("24325-3", LOINC, "Hepatic panel")]),
    ]
    agent.session = types.SimpleNamespace(
        context_manager=CM(),
        metadata={"terminology": terminology},
        start_mlflow_run=lambda *a, **k: None,
        end_mlflow_run=lambda *a, **k: None,
    )

    llm_output = {
        "conditions": None,
        "observations": None,
        "medicationRequests": [{
            "display": "Amoxicillin",
            "terminologySystem": "RXNORM",
            "dose": "500 mg",
            "code": "723",
            "system": RXNORM,
            "validationStatus": "valid",
        }],
        "serviceRequests": [
            {
                "display": "LFT",
                "terminologySystem": "LOINC",
                "code": "24325-3",
                "system": LOINC,
                "validationStatus": "unchecked",
            },
            {
                "display": "Bad order",
                "terminologySystem": "LOINC",
                "code": "99999-9",
                "system": LOINC,
                "validationStatus": "valid",
            },
        ],
    }

    async def loop():
        yield types.SimpleNamespace(
            type=AgentEventType.TEXT_COMPLETE,
            data={"content": json.dumps(llm_output)},
        )

    agent._agentic_loop = loop
    result = asyncio.run(agent.generate(soap_note={"subjective": {}}))

    assert result["conditions"] == []
    assert result["observations"] == []
    assert result["medicationRequests"][0]["code"] is None
    assert result["medicationRequests"][0]["validationStatus"] == "unchecked"
    assert result["serviceRequests"][0]["code"] == "24325-3"
    assert result["serviceRequests"][0]["valueSetUrl"] == VS_SERVICES
    assert result["serviceRequests"][0]["validationStatus"] == "valid"
    assert result["serviceRequests"][1]["code"] is None
    assert result["serviceRequests"][1]["validationStatus"] == "invalid"

    # Must validate cleanly through API response schema.
    response = ClinicalExtractionResponse(**result)
    assert len(response.serviceRequests) == 2


def test_parse_output_normalizes_null_sections_to_empty_lists():
    agent = ClinicalExtractionAgent(Config())
    result = agent._parse_output(json.dumps({"conditions": None, "observations": []}))
    assert result == {
        "conditions": [],
        "observations": [],
        "medicationRequests": [],
        "serviceRequests": [],
    }


def test_prompt_aligns_with_phase_4_rules():
    assert "clinic_terminology" in CLINICAL_EXTRACTION_PROMPT
    assert "Condition.code" in CLINICAL_EXTRACTION_PROMPT
    assert "Observation.code" in CLINICAL_EXTRACTION_PROMPT
    assert "ServiceRequest.code" in CLINICAL_EXTRACTION_PROMPT
    assert "Do NOT include or determine `validationStatus`" in CLINICAL_EXTRACTION_PROMPT
    assert "Do NOT code `medicationRequests`" in CLINICAL_EXTRACTION_PROMPT
    assert "If a section contains no data, return `[]`" in CLINICAL_EXTRACTION_PROMPT
    assert "Never generate SNOMED" not in CLINICAL_EXTRACTION_PROMPT

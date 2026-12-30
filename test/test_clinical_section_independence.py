"""Extraction sections stay populated when only ServiceRequest terminology exists."""

from __future__ import annotations

from services.clinical_terminology.validation import validate_clinical_extraction

VS_URL = "https://hms.drgodly.com/fhir/ValueSet/kumaran-orderable-services"

SR_VS = [{
    "url": VS_URL, "title": "Orderable services", "use": "ServiceRequest.code",
    "description": "Pathology tests and imaging studies",
    "status": "ok", "error_kind": None, "total": 2,
    "concepts": [
        {"system": "http://loinc.org", "code": "1798-8", "display": "Amylase",
         "definition": None, "synonyms": []},
        {"system": "http://loinc.org", "code": "1742-6", "display": "ALT",
         "definition": None, "synonyms": []},
    ],
}]

PARSED = {
    "conditions": [
        {"display": "Possible acute pancreatitis", "terminologySystem": "SNOMED",
         "code": "9999", "system": "http://snomed.info/sct", "valueSetUrl": VS_URL},
    ],
    "observations": [
        {"display": "Temperature", "terminologySystem": "LOINC", "value": "101.2",
         "unit": "F", "code": "83186-1", "system": "http://loinc.org",
         "valueSetUrl": VS_URL},
    ],
    "medicationRequests": [
        {"display": "Pantoprazole 40 mg", "terminologySystem": "RXNORM", "dose": "40 mg",
         "frequency": "once daily", "duration": "14 days", "route": "oral",
         "code": "7640", "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
         "valueSetUrl": VS_URL},
    ],
    "serviceRequests": [
        {"display": "Serum amylase", "terminologySystem": "LOINC", "code": "1798-8",
         "system": "http://loinc.org", "valueSetUrl": VS_URL},
        {"display": "Alanine aminotransferase", "terminologySystem": "LOINC",
         "code": "1742-6", "system": "http://loinc.org", "valueSetUrl": VS_URL},
        {"display": "Whole exome sequencing", "terminologySystem": "LOINC",
         "code": None, "system": None, "valueSetUrl": None},
        {"display": "Hallucinated lab", "terminologySystem": "LOINC", "code": "0000-0",
         "system": "http://loinc.org", "valueSetUrl": VS_URL},
    ],
}


def test_all_four_sections_survive_with_only_service_request_valueset():
    out = validate_clinical_extraction(PARSED, SR_VS)
    assert set(out) == {"conditions", "observations", "medicationRequests", "serviceRequests"}
    for section in ("conditions", "observations", "medicationRequests", "serviceRequests"):
        assert len(out[section]) == len(PARSED[section]), section


def test_no_cross_section_code_reuse_conditions_observations_medications_unchecked():
    out = validate_clinical_extraction(PARSED, SR_VS)
    for section in ("conditions", "observations", "medicationRequests"):
        for item in out[section]:
            assert item["display"]
            assert item["code"] is None
            assert item["system"] is None
            assert item["valueSetUrl"] is None
            assert item["validationStatus"] == "unchecked"


def test_clinical_fields_preserved_when_unchecked():
    out = validate_clinical_extraction(PARSED, SR_VS)
    obs = out["observations"][0]
    assert obs["value"] == "101.2" and obs["unit"] == "F"
    med = out["medicationRequests"][0]
    assert med["dose"] == "40 mg" and med["route"] == "oral"


def test_matching_service_requests_are_valid_with_provenance():
    out = validate_clinical_extraction(PARSED, SR_VS)
    amylase = out["serviceRequests"][0]
    alt = out["serviceRequests"][1]
    assert amylase["validationStatus"] == "valid" and amylase["code"] == "1798-8"
    assert amylase["valueSetUrl"] == VS_URL and amylase["system"] == "http://loinc.org"
    assert alt["validationStatus"] == "valid" and alt["code"] == "1742-6"


def test_unmatched_service_without_code_is_preserved_and_unchecked():
    out = validate_clinical_extraction(PARSED, SR_VS)
    exome = out["serviceRequests"][2]
    assert exome["display"] == "Whole exome sequencing"
    assert exome["code"] is None and exome["system"] is None and exome["valueSetUrl"] is None
    assert exome["validationStatus"] == "unchecked"


def test_hallucinated_service_code_is_cleared_and_invalid_but_service_kept():
    out = validate_clinical_extraction(PARSED, SR_VS)
    bogus = out["serviceRequests"][3]
    assert bogus["display"] == "Hallucinated lab"
    assert bogus["code"] is None and bogus["validationStatus"] == "invalid"


def test_no_terminology_at_all_means_unchecked_not_missing():
    out = validate_clinical_extraction(PARSED, [])
    for section in ("conditions", "observations", "medicationRequests", "serviceRequests"):
        assert len(out[section]) == len(PARSED[section])
        for item in out[section]:
            assert item["validationStatus"] == "unchecked"
            assert item["code"] is None
            assert item["display"]


def test_partial_code_without_system_is_unchecked_when_valueset_absent():
    parsed = dict(PARSED, serviceRequests=[
        {"display": "Serum amylase", "terminologySystem": "LOINC", "code": "1798-8",
         "system": None, "valueSetUrl": None}
    ])
    out = validate_clinical_extraction(parsed, [])
    assert out["serviceRequests"][0]["validationStatus"] == "unchecked"

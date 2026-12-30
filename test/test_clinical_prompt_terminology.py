"""Prompt rules for terminology use and preserving unmatched clinical services."""

from __future__ import annotations

from customagents.reportagent.clinicalprompt import CLINICAL_EXTRACTION_PROMPT as PROMPT


def test_rule10_keeps_plain_text_and_nulls_coding_fields():
    assert "keep the plain-text clinical recommendation" in PROMPT
    assert "set `code`, `system`, and `valueSetUrl` to `null`" in PROMPT


def test_rule10_forbids_omitting_recommendations_for_missing_terminology():
    assert "Never drop, omit, or suppress a clinical recommendation" in PROMPT
    assert "merely because no matching ValueSet concept exists" in PROMPT


def test_ordered_services_are_always_extracted_even_without_a_concept():
    assert "Always extract every clinical service explicitly ordered" in PROMPT
    assert "Whole exome sequencing" in PROMPT
    assert "whether or not any terminology was retrieved" in PROMPT


def test_unmatched_order_is_preserved_with_null_coding():
    assert "instead of omitting it" in PROMPT
    assert "`code`, `system`, and `valueSetUrl` set to `null`" in PROMPT


def test_missing_terminology_never_removes_a_finding():
    assert "never makes a clinical finding disappear" in PROMPT


def test_display_keeps_doctor_wording_not_the_official_description():
    assert "Keep `display` as the original, doctor-facing clinical wording" in PROMPT
    assert "never replace `display` with the concept's long official" in PROMPT


def test_model_does_not_set_validation_status():
    assert "Do NOT include or determine `validationStatus`" in PROMPT
    assert "Validation is performed separately after extraction" in PROMPT


def test_exact_valueset_use_path_restriction_unchanged():
    assert "Only use concepts from ValueSets marked `status: \"ok\"`" in PROMPT
    assert "`ServiceRequest.code` → `serviceRequests`" in PROMPT
    assert 'Ignore ValueSets with `status: "error"`' in PROMPT

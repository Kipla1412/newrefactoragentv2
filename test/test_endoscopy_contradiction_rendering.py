"""Step 4.1 — contradictions in the evidence panel."""

from __future__ import annotations

from customagents.endoscopy.evidence import (
    Contradiction,
    EvidenceBuilder,
    NO_CONTRADICTION_NOTE,
    render_summary,
)


def _bundle(contradictions=None):
    builder = EvidenceBuilder(case_id="END-1")
    builder.add("detection", {"inference_status": "ok", "count": 1,
                              "detections": [{"label": "lesion", "confidence": 0.8,
                                              "bbox": [0, 0, 5, 5]}]})
    builder.add("classification", {"inference_status": "ok", "predicted_label": "polyps",
                                   "confidence": 0.62})
    bundle = builder.build()
    if contradictions is not None:
        bundle.contradictions = contradictions
    return bundle


def test_contradiction_type_is_displayed():
    text = render_summary(_bundle([Contradiction("contradiction", "detector and classifier disagree",
                                                 ("detection", "classification"))]))
    assert "**Contradiction**" in text
    assert "detector and classifier disagree" in text
    assert "stages: detection, classification" in text


def test_incomplete_assessment_type_is_displayed():
    text = render_summary(_bundle([Contradiction("incomplete_assessment", "extent not measured",
                                                 ("detection", "segmentation"))]))
    assert "**Incomplete assessment**" in text
    assert "extent not measured" in text
    assert "detection, segmentation" in text


def test_requires_review_type_is_displayed():
    text = render_summary(_bundle([Contradiction("requires_review", "narrative differs",
                                                 ("vqa", "detection"))]))
    assert "**Requires review**" in text
    assert "narrative differs" in text


def test_empty_list_states_the_rule_limitation():
    text = render_summary(_bundle([]))
    assert NO_CONTRADICTION_NOTE in text
    assert "clinically normal" in text
    assert "**Evidence conflicts**" in text


def test_missing_attribute_defaults_to_the_empty_message():
    text = render_summary(_bundle())
    assert NO_CONTRADICTION_NOTE in text


def test_multiple_contradictions_are_all_rendered():
    text = render_summary(_bundle([
        Contradiction("contradiction", "first", ("detection", "classification")),
        Contradiction("incomplete_assessment", "second", ("detection", "segmentation")),
        Contradiction("requires_review", "third", ("vqa",)),
    ]))
    for expected in ("first", "second", "third", "**Contradiction**",
                     "**Incomplete assessment**", "**Requires review**"):
        assert expected in text


def test_dict_shaped_contradictions_are_rendered():
    text = render_summary(_bundle([
        {"kind": "contradiction", "detail": "from dict", "stages": ["detection"]}
    ]))
    assert "from dict" in text
    assert "stages: detection" in text


def test_malformed_entries_do_not_raise():
    text = render_summary(_bundle([None, {}, {"kind": None}, "nonsense"]))
    assert "**Evidence conflicts**" in text
    assert "unknown" in text
    assert "no explanation recorded" in text
    assert "unspecified" in text


def test_existing_stage_table_is_preserved():
    text = render_summary(_bundle([]))
    assert "| Stage | Status | Observed | Key evidence | Uncertainty |" in text
    assert "| detection | ok | yes |" in text
    assert "| classification | ok | yes |" in text


def test_panel_does_not_assert_clinical_normality():
    text = render_summary(_bundle([])).lower()
    assert "clinically normal" in text
    assert "is not a statement" in text

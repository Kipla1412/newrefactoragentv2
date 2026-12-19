"""Step 8.3 (G7) — report output must match the structured evidence."""

from __future__ import annotations

import pytest

from tools.builtin.endo_report_tool import (
    EndoReportParams,
    _build_report_script,
    _classification_line,
    _contradictions_section,
    _detection_line,
    _segmentation_line,
)


def _script(**overrides):
    payload = {
        "case_id": "END-1",
        "detections": [],
        "detection_status": {"status": "ok"},
        "classification": {},
        "classification_status": {"status": "ok"},
        "segmentation": {},
        "segmentation_status": {"status": "ok"},
        "contradictions": [],
        "degraded": False,
        "vqa_notes": [],
    }
    payload.update(overrides)
    return _build_report_script(payload)


# 1 ── successful detection with one lesion
def test_one_lesion_is_reported_as_one():
    line = _detection_line([{"label": "lesion", "confidence": 0.8}], {"status": "ok"})
    assert line == "- **Candidate Detections:** 1"


# 2 ── successful detection with zero lesions
def test_zero_lesions_is_a_real_zero_only_when_observed():
    assert _detection_line([], {"status": "ok"}) == "- **Candidate Detections:** 0"


# 3 ── failed or missing detection
@pytest.mark.parametrize("status", ["failed", "checkpoint_missing", "blocked"])
def test_failed_detection_is_not_assessed(status):
    line = _detection_line([], {"status": status})
    assert "Not assessed" in line
    assert "0" not in line.replace("Not assessed", "")


# 4 ── classification failure invents no label
def test_classification_failure_does_not_invent_a_label():
    line = _classification_line({"predicted_label": "polyps"}, {"status": "failed"})
    assert "Not assessed" in line
    assert "polyps" not in line


def test_classification_observed_value_is_reported():
    line = _classification_line(
        {"predicted_label": "polyps", "confidence": 0.62}, {"status": "ok"}
    )
    assert "polyps" in line and "0.62" in line


# 5 ── segmentation failure reports no coverage
def test_segmentation_failure_does_not_report_zero_coverage():
    line = _segmentation_line({}, {"status": "checkpoint_missing"})
    assert "Not assessed" in line
    assert "%" not in line


def test_segmentation_observed_keeps_coverage():
    line = _segmentation_line(
        {"coverage_percent": 2.5, "mask_pixels": 100, "num_regions": 1}, {"status": "ok"}
    )
    assert "2.5%" in line and "100 px" in line


# 6 ── VQA failure invents no observations
def test_report_does_not_read_structured_vqa_output():
    import inspect

    source = inspect.getsource(__import__(
        "tools.builtin.endo_report_tool", fromlist=["x"]))
    assert '"vqa"' not in source, "report must not render VQA metadata as findings"
    script = _script()
    assert "VQA_NOTES" not in script


# 7 ── contradictions appear in the report
def test_contradictions_are_embedded_in_the_report():
    script = _script(contradictions=[
        {"kind": "contradiction", "detail": "models disagree",
         "stages": ["detection", "classification"]},
    ])
    assert "**Contradiction**" in script
    assert "models disagree" in script
    assert "stages: detection, classification" in script
    assert "No contradictions detected" not in script


# 8 ── empty contradictions show the limitation statement
def test_empty_contradictions_show_limit_statement():
    script = _script(contradictions=[])
    assert "No contradictions detected by the configured rules." in script
    assert "not a statement that the image is clinically normal" in script


# 9 ── degraded never shows No / ROUTINE conclusions
def test_degraded_report_guards_the_conclusions():
    script = _script(degraded=True)
    assert "DEGRADED = True" in script
    assert 'priority = "Not assessed (degraded)"' in script
    assert 'specialist_text = "Not assessed"' in script


def test_non_degraded_report_keeps_original_conclusions():
    script = _script(degraded=False)
    assert "DEGRADED = False" in script
    assert 'specialist_text = "Yes" if specialist_flag else "No"' in script


# 10 ── report failure handled separately from stage success
def test_report_params_default_to_non_degraded_with_no_contradictions():
    params = EndoReportParams()
    assert params.degraded is False
    assert params.contradictions == []
    assert params.classification_status == {}
    assert params.detection_status == {}
    assert params.segmentation_status == {}


def test_malformed_contradictions_do_not_break_the_script():
    script = _script(contradictions=[None, {}, "junk"])
    assert "## Evidence Conflicts" in script
    assert "unknown" in script


# cross-check: every status-bearing line derives from the same status source
def test_all_stage_lines_derive_from_status_not_content():
    script = _script(
        classification={"predicted_label": "polyps", "confidence": 0.9},
        classification_status={"status": "failed"},
        detections=[{"label": "lesion"}],
        detection_status={"status": "failed"},
        segmentation={"coverage_percent": 9.9, "mask_pixels": 5},
        segmentation_status={"status": "failed"},
    )
    # The payload JSON is embedded verbatim, so assert on the rendered lines.
    assert "CLASSIFICATION_LINE = '- **Classification:** Not assessed (`failed`)'" in script
    assert "DETECTION_LINE = '- **Detection:** Not assessed (`failed`)'" in script
    assert "SEGMENTATION_LINE = '- **Segmentation:** Not assessed (`failed`)'" in script

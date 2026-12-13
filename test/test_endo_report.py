"""Regression tests — segmentation reporting must not imply zero coverage."""

from __future__ import annotations

from tools.builtin.endo_report_tool import (
    EndoReportParams,
    _build_report_script,
    _segmentation_line,
)


def test_missing_segmentation_says_not_assessed():
    line = _segmentation_line({}, {})
    assert "Not assessed" in line
    assert "Coverage" not in line
    assert "0.0%" not in line


def test_failed_segmentation_reports_its_status():
    line = _segmentation_line({}, {"status": "checkpoint_missing"})
    assert "Not assessed" in line
    assert "checkpoint_missing" in line
    assert "0.0%" not in line


def test_failed_status_is_reported_even_if_a_dict_is_present():
    line = _segmentation_line(
        {"inference_status": "failed", "mask_produced": False},
        {"status": "failed"},
    )
    assert "Not assessed" in line
    assert "failed" in line


def test_valid_segmentation_shows_real_coverage():
    line = _segmentation_line(
        {
            "inference_status": "ok",
            "mask_produced": True,
            "coverage_percent": 12.75,
            "mask_pixels": 3400,
            "num_regions": 2,
        },
        {"status": "ok"},
    )
    assert "Segmentation Coverage" in line
    assert "12.75%" in line
    assert "3400 px" in line
    assert "2 region(s)" in line


def test_valid_segmentation_with_zero_coverage_is_still_assessed():
    """A real mask with no lesion is a finding of 0%, not 'not assessed'."""
    line = _segmentation_line(
        {"inference_status": "ok", "mask_produced": True,
         "coverage_percent": 0.0, "mask_pixels": 0, "num_regions": 0},
        {"status": "ok"},
    )
    assert "Not assessed" not in line
    assert "0.0%" in line


def test_report_script_embeds_the_computed_line():
    script = _build_report_script({
        "case_id": "END-1",
        "segmentation": {},
        "segmentation_status": {"status": "config_missing"},
    })
    assert "Not assessed" in script
    assert "config_missing" in script
    assert "seg_info.get('coverage_percent', 0.0)" not in script


def test_params_accept_segmentation_status():
    params = EndoReportParams(
        segmentation_status={"status": "checkpoint_missing"},
    )
    assert params.segmentation_status["status"] == "checkpoint_missing"


def test_missing_segmentation_is_never_rendered_as_zero():
    script = _build_report_script({"case_id": "END-2"})
    assert "Segmentation Coverage" not in script

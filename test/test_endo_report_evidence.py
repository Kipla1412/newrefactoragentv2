"""Step 6 — evidence-aware report content."""

from __future__ import annotations

import asyncio

import pytest
from PIL import Image

from tools.base import ToolResult
from tools.builtin.endo_report_tool import (
    EndoReportParams,
    _build_report_script,
    _contradictions_section,
)
from customagents.endoscopy import endo_triage_workflow as wf


def test_each_contradiction_kind_is_rendered():
    lines = _contradictions_section([
        {"kind": "contradiction", "detail": "models disagree", "stages": ["detection", "classification"]},
        {"kind": "incomplete_assessment", "detail": "no mask", "stages": ["segmentation"]},
        {"kind": "requires_review", "detail": "narrative differs", "stages": ["vqa"]},
    ])
    text = chr(10).join(lines)
    assert "**Contradiction**" in text and "models disagree" in text
    assert "**Incomplete assessment**" in text and "no mask" in text
    assert "**Requires review**" in text and "narrative differs" in text
    assert "stages: detection, classification" in text
    assert lines[0] == "## Evidence Conflicts"


def test_empty_list_states_the_limitation():
    text = chr(10).join(_contradictions_section([]))
    assert "No contradictions detected by the configured rules." in text
    assert "not a statement that the image is clinically normal" in text


def test_malformed_entries_do_not_crash():
    text = chr(10).join(_contradictions_section([None, {}, {"kind": None}, "junk", 42]))
    assert "**unknown**" in text
    assert "no explanation recorded" in text
    assert "unspecified" in text


def test_non_list_input_is_tolerated():
    assert "No contradictions detected" in chr(10).join(_contradictions_section(None))
    assert "No contradictions detected" in chr(10).join(_contradictions_section("bad"))


def test_degraded_report_avoids_reassuring_conclusions():
    script = _build_report_script({
        "case_id": "END-1", "degraded": True,
        "classification": {}, "classification_status": {"status": "failed"},
        "detections": [], "detection_status": {"status": "failed"},
        "segmentation": {}, "segmentation_status": {"status": "failed"},
        "contradictions": [],
    })
    assert "DEGRADED = True" in script
    assert "Not assessed (degraded)" in script
    assert 'specialist_text = "Not assessed"' in script
    assert 'priority = "ROUTINE"' in script or "ROUTINE" in script


def test_non_degraded_report_keeps_existing_behaviour():
    script = _build_report_script({
        "case_id": "END-1", "degraded": False,
        "classification": {"predicted_label": "polyps", "confidence": 0.6},
        "classification_status": {"status": "ok"},
        "detections": [{"label": "lesion"}], "detection_status": {"status": "ok"},
        "segmentation": {"mask_pixels": 1, "coverage_percent": 1.0},
        "segmentation_status": {"status": "ok"}, "contradictions": [],
    })
    assert "DEGRADED = False" in script
    assert 'specialist_text = "Yes" if specialist_flag else "No"' in script


def test_reduced_parameters_remain_compatible():
    params = EndoReportParams()
    assert params.contradictions == []
    assert params.degraded is False
    script = _build_report_script({"case_id": "END-1"})
    assert "## Evidence Conflicts" in script


# --- workflow integration --------------------------------------------------


class Fake:
    def __init__(self, metadata=None, success=True):
        self._metadata = metadata or {}
        self._success = success
        self.params = None

    async def execute(self, invocation):
        self.params = invocation.params
        if self._success:
            return ToolResult.success_result("ok", metadata=self._metadata)
        return ToolResult.error_result("boom", metadata=self._metadata)


DET = {"inference_status": "ok", "count": 0, "detections": [], "image_size": [8, 8]}
CLS = {"inference_status": "ok", "predicted_label": "normal-cecum", "confidence": 0.7}
SEG = {"inference_status": "ok", "mask_pixels": 0, "coverage_percent": 0.0}
VQA = {"vqa_status": "blocked"}
REP = {"priority": "ROUTINE", "requires_specialist_review": False, "report_markdown": "# R"}


@pytest.fixture()
def image(tmp_path):
    p = tmp_path / "f.png"
    Image.new("RGB", (8, 8), (0, 0, 0)).save(p)
    return p


def test_workflow_passes_contradictions_and_degraded(monkeypatch, image):
    report = Fake(REP)
    mapping = {"EndoDetectTool": Fake(DET), "EndoClassifyTool": Fake(CLS),
               "EndoSegmentTool": Fake(SEG), "EndoVQATool": Fake(VQA),
               "EndoReportTool": report}
    for name, fake in mapping.items():
        monkeypatch.setattr(wf, name, lambda config, _f=fake: _f)
    asyncio.run(wf.run_endo_triage(str(image), case_id="E", gpu=None))
    assert "contradictions" in report.params
    assert "degraded" in report.params
    assert isinstance(report.params["contradictions"], list)


def test_contradiction_detection_runs_exactly_once(monkeypatch, image):
    calls = {"n": 0}
    real = wf.detect_contradictions

    def counting(bundle):
        calls["n"] += 1
        return real(bundle)

    monkeypatch.setattr(wf, "detect_contradictions", counting)
    mapping = {"EndoDetectTool": Fake(DET), "EndoClassifyTool": Fake(CLS),
               "EndoSegmentTool": Fake(SEG), "EndoVQATool": Fake(VQA),
               "EndoReportTool": Fake(REP)}
    for name, fake in mapping.items():
        monkeypatch.setattr(wf, name, lambda config, _f=fake: _f)
    asyncio.run(wf.run_endo_triage(str(image), case_id="E", gpu=None))
    assert calls["n"] == 1

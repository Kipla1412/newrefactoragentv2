"""Step 5 — resilient partial evidence handling."""

from __future__ import annotations

import asyncio

import pytest
from PIL import Image

from tools.base import ToolResult
from tools.builtin.endo_report_tool import _classification_line
from customagents.endoscopy import endo_triage_workflow as wf

DET_OK = {"inference_status": "ok", "count": 1, "image_size": [64, 64],
          "detections": [{"label": "lesion", "confidence": 0.8, "bbox": [1, 2, 30, 40],
                          "bbox_format": "xyxy_pixels"}],
          "weight_path": "/weights/yolov8_endo.pt", "device": "cpu"}
CLS_OK = {"inference_status": "ok", "predicted_label": "polyps",
          "predicted_class_index": 6, "confidence": 0.62,
          "label_source": "checkpoint_config", "matched_keys": 152, "total_keys": 152,
          "weight_path": "/weights/kvasir_vit_cls.bin", "device": "cpu"}
SEG_OK = {"inference_status": "ok", "mask_pixels": 100, "coverage_percent": 2.5,
          "num_regions": 1, "mask_produced": True, "preprocessing_verified": False,
          "weight_path": "/weights/KvasirSEG.pth", "threshold": 0.5,
          "threshold_source": "project_choice"}
VQA_OK = {"vqa_status": "ok", "answer": "reddish region"}
REPORT_OK = {"priority": "MEDIUM", "requires_specialist_review": True,
             "report_markdown": "# Report"}


class Fake:
    def __init__(self, metadata=None, success=True, error="boom", raises=False):
        self._metadata = metadata or {}
        self._success = success
        self._error = error
        self._raises = raises

    async def execute(self, invocation):
        if self._raises:
            raise RuntimeError("unexpected tool exception")
        if self._success:
            return ToolResult.success_result("ok", metadata=self._metadata)
        return ToolResult.error_result(self._error, metadata=self._metadata)


@pytest.fixture()
def image(tmp_path):
    path = tmp_path / "frame_9.png"
    Image.new("RGB", (64, 64), (120, 80, 70)).save(path)
    return path


def _wire(monkeypatch, **tools):
    defaults = {"detect": Fake(DET_OK), "classify": Fake(CLS_OK), "segment": Fake(SEG_OK),
                "vqa": Fake(VQA_OK), "report": Fake(REPORT_OK)}
    defaults.update(tools)
    monkeypatch.setattr(wf, "EndoDetectTool", lambda config: defaults["detect"])
    monkeypatch.setattr(wf, "EndoClassifyTool", lambda config: defaults["classify"])
    monkeypatch.setattr(wf, "EndoSegmentTool", lambda config: defaults["segment"])
    monkeypatch.setattr(wf, "EndoVQATool", lambda config: defaults["vqa"])
    monkeypatch.setattr(wf, "EndoReportTool", lambda config: defaults["report"])


def _run(image):
    return asyncio.run(wf.run_endo_triage(str(image), case_id="END-9", gpu=None))


def test_detection_failure_does_not_stop_other_stages(monkeypatch, image):
    _wire(monkeypatch, detect=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["evidence"]["stages"]["detection"]["status"] == "failed"
    assert payload["evidence"]["stages"]["classification"]["status"] == "ok"
    assert payload["evidence"]["stages"]["segmentation"]["status"] == "ok"
    assert payload["report_markdown"] == "# Report"


def test_detection_raising_is_treated_as_failure(monkeypatch, image):
    _wire(monkeypatch, detect=Fake(raises=True))
    payload = _run(image)
    assert payload["detection_status"]["status"] == "failed"
    assert payload["evidence"]["stages"]["detection"]["status"] == "failed"


def test_classification_failure_keeps_detection_and_reports_not_assessed(monkeypatch, image):
    _wire(monkeypatch, classify=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["classification_status"]["status"] == "failed"
    assert payload["detections"]["count"] == 1
    assert payload["evidence"]["stages"]["classification"]["status"] == "failed"
    assert payload["evidence"]["stages"]["classification"]["observed"] is False
    assert "Not assessed" in _classification_line({}, payload["classification_status"])


def test_segmentation_failure_is_recorded(monkeypatch, image):
    _wire(monkeypatch, segment=Fake({"inference_status": "checkpoint_missing"}, success=False))
    payload = _run(image)
    seg = payload["evidence"]["stages"]["segmentation"]
    assert seg["status"] == "missing"
    assert seg["summary"] == {}
    assert payload["segmentation_status"]["status"] == "checkpoint_missing"


def test_vqa_failure_is_recorded(monkeypatch, image):
    _wire(monkeypatch, vqa=Fake({"vqa_status": "blocked"}, success=False))
    payload = _run(image)
    assert payload["evidence"]["stages"]["vqa"]["status"] == "blocked"


def test_all_stages_failing_still_returns_a_payload(monkeypatch, image):
    _wire(
        monkeypatch,
        detect=Fake({"inference_status": "failed"}, success=False),
        classify=Fake({"inference_status": "failed"}, success=False),
        segment=Fake({"inference_status": "failed"}, success=False),
        vqa=Fake({"vqa_status": "failed"}, success=False),
        report=Fake({"inference_status": "failed"}, success=False),
    )
    payload = _run(image)
    assert payload["report_status"]["status"] == "failed"
    assert payload["report_markdown"] is None
    stages = payload["evidence"]["stages"]
    assert stages["detection"]["status"] == "failed"
    assert stages["classification"]["status"] == "failed"
    # Nothing was observed, so VQA is not attempted — its failure flag would be
    # meaningless here. It must simply not be recorded as observed.
    assert stages.get("vqa") is None or stages["vqa"]["observed"] is False
    assert stages["detection"]["summary"] == {}
    assert stages["classification"]["summary"] == {}


def test_report_failure_preserves_analysis(monkeypatch, image):
    _wire(monkeypatch, report=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["report_status"]["status"] == "failed"
    assert payload["detections"]["count"] == 1
    assert payload["evidence"]["stages"]["segmentation"]["status"] == "ok"


def test_all_stages_succeed(monkeypatch, image):
    _wire(monkeypatch)
    payload = _run(image)
    stages = payload["evidence"]["stages"]
    assert all(stage["status"] == "ok" for stage in stages.values())
    assert payload["report_status"]["status"] == "ok"


def test_missing_evidence_creates_no_artificial_contradictions(monkeypatch, image):
    _wire(
        monkeypatch,
        detect=Fake({"inference_status": "failed"}, success=False),
        classify=Fake({"inference_status": "failed"}, success=False),
    )
    payload = _run(image)
    kinds = [c["kind"] for c in payload["evidence"]["contradictions"]]
    assert kinds == []


def test_classification_line_not_assessed_for_missing_status():
    assert "Not assessed" in _classification_line({}, {})
    assert "Not assessed" in _classification_line({}, {"status": "failed"})
    assert "Not assessed" in _classification_line({}, {"status": "checkpoint_missing"})


def test_classification_line_renders_observed_values():
    line = _classification_line(
        {"predicted_label": "polyps", "confidence": 0.62}, {"status": "ok"}
    )
    assert "polyps" in line and "0.62" in line and "Not assessed" not in line
    assert "unknown" in _classification_line({}, {"status": "ok"})

"""Step 3 — workflow EvidenceBundle integration (tools mocked, no Modal)."""

from __future__ import annotations

import asyncio
import pathlib

import pytest
from PIL import Image

from tools.base import ToolResult
from customagents.endoscopy import endo_triage_workflow as wf

DETECT_OK = {"inference_status": "ok", "count": 1, "image_size": [64, 64],
             "detections": [{"label": "lesion", "confidence": 0.8, "bbox": [1, 2, 30, 40],
                             "bbox_format": "xyxy_pixels"}],
             "weight_path": "/weights/yolov8_endo.pt", "device": "cpu", "inference_ms": 5.0}
CLASSIFY_OK = {"inference_status": "ok", "predicted_label": "polyps",
               "predicted_class_index": 6, "confidence": 0.62,
               "label_source": "checkpoint_config", "matched_keys": 152, "total_keys": 152,
               "weight_path": "/weights/kvasir_vit_cls.bin", "device": "cpu"}
SEGMENT_OK = {"inference_status": "ok", "mask_pixels": 100, "coverage_percent": 2.5,
              "num_regions": 1, "mask_produced": True,
              "preprocessing_verified": False, "weight_path": "/weights/KvasirSEG.pth",
              "threshold": 0.5, "threshold_source": "project_choice"}
VQA_OK = {"vqa_status": "ok", "answer": "A reddish region is visible",
          "model": "openai/gpt-4o-mini", "uncertainty": ["no histology"]}
REPORT_OK = {"priority": "MEDIUM", "requires_specialist_review": True,
             "report_markdown": "# Report"}


class Fake:
    def __init__(self, metadata=None, success=True, error="boom"):
        self._metadata = metadata or {}
        self._success = success
        self._error = error

    async def execute(self, invocation):
        if self._success:
            return ToolResult.success_result("ok", metadata=self._metadata)
        return ToolResult.error_result(self._error, metadata=self._metadata)


@pytest.fixture()
def image(tmp_path):
    path = tmp_path / "frame_42.png"
    Image.new("RGB", (64, 64), (120, 80, 70)).save(path)
    return path


def _wire(monkeypatch, *, detect=None, classify=None, segment=None, vqa=None, report=None):
    monkeypatch.setattr(wf, "EndoDetectTool", lambda config: detect or Fake(DETECT_OK))
    monkeypatch.setattr(wf, "EndoClassifyTool", lambda config: classify or Fake(CLASSIFY_OK))
    monkeypatch.setattr(wf, "EndoSegmentTool", lambda config: segment or Fake(SEGMENT_OK))
    monkeypatch.setattr(wf, "EndoVQATool", lambda config: vqa or Fake(VQA_OK))
    monkeypatch.setattr(wf, "EndoReportTool", lambda config: report or Fake(REPORT_OK))


def _run(image, **kwargs):
    return asyncio.run(wf.run_endo_triage(str(image), case_id="END-1", gpu=None, **kwargs))


def test_all_stages_recorded(monkeypatch, image):
    _wire(monkeypatch)
    payload = _run(image)
    stages = payload["evidence"]["stages"]
    assert set(stages) == {"detection", "classification", "segmentation", "vqa"}
    assert all(stage["status"] == "ok" for stage in stages.values())
    assert all(stage["observed"] is True for stage in stages.values())
    assert "**Evidence conflicts**" in payload["evidence_summary"]
    assert "No contradictions detected" in payload["evidence_summary"]
    assert "| detection | ok | yes |" in payload["evidence_summary"]


def test_missing_segmentation_checkpoint(monkeypatch, image):
    _wire(monkeypatch, segment=Fake({"inference_status": "checkpoint_missing"}, success=False))
    payload = _run(image)
    seg = payload["evidence"]["stages"]["segmentation"]
    assert seg["status"] == "missing"
    assert seg["observed"] is False
    assert seg["summary"] == {}
    assert "| segmentation | missing | no | - |" in payload["evidence_summary"]


def test_blocked_vqa(monkeypatch, image):
    _wire(monkeypatch, vqa=Fake({"vqa_status": "blocked"}, success=False))
    payload = _run(image)
    stage = payload["evidence"]["stages"]["vqa"]
    assert stage["status"] == "blocked"
    assert stage["observed"] is False


def test_failed_detection_is_recorded_not_fatal(monkeypatch, image):
    _wire(monkeypatch, detect=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["detection_status"]["status"] == "failed"
    assert payload["evidence"]["stages"]["detection"]["status"] == "failed"
    assert payload["evidence"]["stages"]["detection"]["observed"] is False
    assert payload["classification"]["inference_status"] == "ok"


def test_partial_bundle_when_segmentation_not_attempted(monkeypatch, image):
    # No detections and a failed classifier: nothing to segment or ask about.
    _wire(
        monkeypatch,
        detect=Fake({**DETECT_OK, "count": 0, "detections": []}, success=True),
        classify=Fake({"inference_status": "failed"}, success=False),
    )
    payload = _run(image, question="q")
    stage = payload["evidence"]["stages"]["segmentation"]
    assert stage["status"] == "skipped"
    assert stage["observed"] is False


def test_image_id_propagates_from_the_file_stem(monkeypatch, image):
    _wire(monkeypatch)
    payload = _run(image)
    assert payload["image_id"] == "frame_42"
    assert payload["evidence"]["image_id"] == "frame_42"


def test_existing_payload_fields_are_preserved(monkeypatch, image):
    _wire(monkeypatch)
    payload = _run(image)
    for key in ("case_id", "detections", "classification", "priority",
                "requires_specialist_review", "report_markdown", "segmentation_status"):
        assert key in payload, key
    assert payload["report_markdown"] == "# Report"


def test_evidence_is_json_serializable(monkeypatch, image):
    import json
    _wire(monkeypatch)
    payload = _run(image)
    json.dumps(payload["evidence"], default=str)
    assert payload["evidence"]["evidence_id"]
    assert payload["evidence"]["created_utc"].endswith("+00:00")

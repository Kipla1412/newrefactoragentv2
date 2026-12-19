"""Step 5.1 — detection reporting, degraded flag, report-failure safety."""

from __future__ import annotations

import asyncio

import pytest
from PIL import Image

from tools.base import ToolResult
from tools.builtin.endo_report_tool import _detection_line
from customagents.endoscopy import endo_triage_workflow as wf
from customagents.endoscopy.evidence import EvidenceBuilder


# --- report: detection line -------------------------------------------------


def test_detection_ok_with_zero_is_a_real_finding():
    assert _detection_line([], {"status": "ok"}).strip() == "- **Candidate Detections:** 0"


def test_detection_failure_is_not_assessed():
    line = _detection_line([], {"status": "failed"})
    assert "Not assessed" in line and "failed" in line
    assert "0" not in line


def test_detection_checkpoint_missing_is_not_assessed():
    line = _detection_line([], {"inference_status": "checkpoint_missing"})
    assert "Not assessed" in line and "checkpoint_missing" in line


def test_missing_detection_status_with_empty_list_is_not_assessed():
    assert "Not assessed" in _detection_line([], {})


def test_missing_status_with_detections_still_counts():
    assert "1" in _detection_line([{"label": "lesion"}], {})


# --- _is_degraded ----------------------------------------------------------


def _bundle(det="ok", cls="ok", seg=None, vqa=None):
    b = EvidenceBuilder()
    status = {"ok": "ok", "failed": "failed", "missing": "checkpoint_missing",
              "skipped": "skipped", "blocked": "blocked"}
    if det is not None:
        b.add("detection", {"inference_status": status[det]})
    if cls is not None:
        b.add("classification", {"inference_status": status[cls]})
    if seg is not None:
        b.add("segmentation", {"inference_status": status[seg]} if seg != "skipped" else None,
              skipped=(seg == "skipped"))
    if vqa is not None:
        b.add("vqa", {"vqa_status": status[vqa]} if vqa != "skipped" else None,
              skipped=(vqa == "skipped"))
    return b.build()


def test_not_degraded_when_required_stages_ok():
    assert wf._is_degraded(_bundle(seg="ok", vqa="ok"), True) is False


def test_skipped_optional_stages_are_not_degradation():
    assert wf._is_degraded(_bundle(seg="skipped", vqa="skipped"), True) is False


def test_failed_detection_is_degraded():
    assert wf._is_degraded(_bundle(det="failed", seg="ok"), True) is True


def test_failed_classification_is_degraded():
    assert wf._is_degraded(_bundle(cls="failed", seg="ok"), True) is True


def test_missing_segmentation_is_degraded():
    assert wf._is_degraded(_bundle(seg="missing", vqa="ok"), True) is True


def test_failed_report_is_degraded():
    assert wf._is_degraded(_bundle(seg="ok", vqa="ok"), False) is True


# --- workflow integration --------------------------------------------------


DET_OK = {"inference_status": "ok", "count": 1, "image_size": [64, 64],
          "detections": [{"label": "lesion", "confidence": 0.8, "bbox": [1, 2, 30, 40],
                          "bbox_format": "xyxy_pixels"}]}
CLS_OK = {"inference_status": "ok", "predicted_label": "polyps", "confidence": 0.62,
          "label_source": "checkpoint_config"}
SEG_OK = {"inference_status": "ok", "mask_pixels": 10, "coverage_percent": 1.0,
          "mask_produced": True}
VQA_OK = {"vqa_status": "ok", "answer": "region"}
REPORT_OK = {"priority": "MEDIUM", "requires_specialist_review": True,
             "report_markdown": "# Report"}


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


@pytest.fixture()
def image(tmp_path):
    p = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), (1, 2, 3)).save(p)
    return p


def _wire(monkeypatch, **tools):
    defaults = {"detect": Fake(DET_OK), "classify": Fake(CLS_OK), "segment": Fake(SEG_OK),
                "vqa": Fake(VQA_OK), "report": Fake(REPORT_OK)}
    defaults.update(tools)
    for name, cls in (("detect", "EndoDetectTool"), ("classify", "EndoClassifyTool"),
                      ("segment", "EndoSegmentTool"), ("vqa", "EndoVQATool"),
                      ("report", "EndoReportTool")):
        monkeypatch.setattr(wf, cls, lambda config, _f=defaults[name]: _f)
    return defaults


def _run(image):
    return asyncio.run(wf.run_endo_triage(str(image), case_id="END-1", gpu=None))


def test_degraded_false_when_everything_succeeds(monkeypatch, image):
    _wire(monkeypatch)
    assert _run(image)["degraded"] is False


def test_degraded_true_on_detection_failure(monkeypatch, image):
    tools = _wire(monkeypatch, detect=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["degraded"] is True
    assert payload["detection_status"]["status"] == "failed"
    assert tools["report"].params["detection_status"]["status"] == "failed"


def test_report_receives_good_detection_status(monkeypatch, image):
    tools = _wire(monkeypatch)
    _run(image)
    assert tools["report"].params["detection_status"]["status"] == "ok"


def test_report_failure_leaves_priority_none_and_degraded(monkeypatch, image):
    _wire(monkeypatch, report=Fake({"inference_status": "failed"}, success=False))
    payload = _run(image)
    assert payload["priority"] is None
    assert payload["degraded"] is True
    assert payload["report_status"]["status"] == "failed"
    assert payload["report_markdown"] is None


def test_skipped_vqa_does_not_degrade(monkeypatch, image):
    # Detection ok with zero boxes and classification ok -> stages attempted;
    # drop segmentation/VQA to skipped by making nothing observable.
    _wire(
        monkeypatch,
        detect=Fake({**DET_OK, "count": 0, "detections": []}, success=True),
        classify=Fake({**CLS_OK}, success=True),
    )
    payload = _run(image)
    assert payload["degraded"] is False

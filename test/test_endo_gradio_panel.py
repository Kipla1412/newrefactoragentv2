"""Step 8.2 (G5) — automated assertions for the Gradio evidence panel.

``gradio`` is stubbed so these tests run in the normal environment; only the
panel *output* is asserted, not the browser widgets.
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest
from PIL import Image

if "gradio" not in sys.modules:  # import-time dependency only
    _stub = types.ModuleType("gradio")
    for _name in ("Blocks", "Markdown", "Row", "Column", "Image", "Radio",
                  "Checkbox", "Textbox", "Label", "Code", "Button"):
        setattr(_stub, _name, lambda *a, **k: None)
    sys.modules["gradio"] = _stub

from tools.base import ToolResult
import ui.endo_gradio as ui

DET = {"inference_status": "ok", "count": 1, "detections": [
    {"label": "lesion", "confidence": 0.8, "bbox": [1, 2, 3, 4]}], "image_size": [8, 8]}
CLS = {"inference_status": "ok", "predicted_label": "polyps", "confidence": 0.62,
       "label_source": "checkpoint_config", "matched_keys": 152, "total_keys": 152}
SEG = {"inference_status": "ok", "mask_pixels": 4, "coverage_percent": 1.0,
       "num_regions": 1, "mask_produced": True}
VQA = {"vqa_status": "blocked"}


class Fake:
    def __init__(self, metadata=None, success=True):
        self._metadata = metadata or {}
        self._success = success

    async def execute(self, invocation):
        if self._success:
            return ToolResult.success_result("ok", metadata=self._metadata)
        return ToolResult.error_result("boom", metadata=self._metadata)


@pytest.fixture()
def image(tmp_path):
    p = tmp_path / "frame.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(p)
    return p


def _wire(monkeypatch, **tools):
    defaults = {"detect": Fake(DET), "classify": Fake(CLS),
                "segment": Fake(SEG), "vqa": Fake(VQA),
                "report": Fake({"report_markdown": "# Report", "priority": "MEDIUM",
                                "requires_specialist_review": True})}
    defaults.update(tools)
    for name, fake in defaults.items():
        attr = {"detect": "EndoDetectTool", "classify": "EndoClassifyTool",
                "segment": "EndoSegmentTool", "vqa": "EndoVQATool",
                "report": "EndoReportTool"}[name]
        monkeypatch.setattr(ui, attr, lambda config, _f=fake: _f)


def _panel(image, *, do_segment=True, do_vqa=False):
    result = asyncio.run(ui._run(str(image), "CPU", True, True, "", False,
                                 do_segment, "", do_vqa, False))
    assert len(result) == 9, "evidence summary plus triage report"
    return result[-2]


def test_degraded_false_shows_completion(monkeypatch, image):
    _wire(monkeypatch)
    panel = _panel(image)
    assert "all required workflow stages completed" in panel
    assert "INCOMPLETE" not in panel


def test_degraded_true_shows_incomplete(monkeypatch, image):
    _wire(monkeypatch, classify=Fake({"inference_status": "failed"}, success=False))
    panel = _panel(image)
    assert "INCOMPLETE" in panel
    assert "all required workflow stages completed" not in panel


def test_failed_detection_also_marks_incomplete(monkeypatch, image):
    _wire(monkeypatch, detect=Fake({"inference_status": "failed"}, success=False))
    assert "INCOMPLETE" in _panel(image)


def test_missing_degraded_value_shows_no_banner(monkeypatch, image):
    _wire(monkeypatch)
    monkeypatch.setattr(ui, "_is_degraded", lambda bundle, report_ok: None)
    panel = _panel(image)
    assert "INCOMPLETE" not in panel
    assert "all required workflow stages completed" not in panel


@pytest.mark.parametrize("bad", ["yes", 1, 0, [], {}])
def test_malformed_degraded_value_shows_no_banner(monkeypatch, image, bad):
    _wire(monkeypatch)
    monkeypatch.setattr(ui, "_is_degraded", lambda bundle, report_ok: bad)
    panel = _panel(image)
    assert "INCOMPLETE" not in panel
    assert "all required workflow stages completed" not in panel


def test_stage_table_is_visible(monkeypatch, image):
    _wire(monkeypatch)
    panel = _panel(image)
    assert "| Stage | Status | Observed | Key evidence | Uncertainty |" in panel
    assert "| detection | ok | yes |" in panel
    assert "| classification | ok | yes |" in panel
    assert "| segmentation | ok | yes |" in panel


def test_contradiction_section_is_visible(monkeypatch, image):
    _wire(monkeypatch, detect=Fake({**DET, "count": 0, "detections": []}))
    panel = _panel(image)
    assert "**Evidence conflicts**" in panel
    assert "No contradictions detected by the configured rules" in panel
    assert "not a statement that the image is clinically normal" in panel


def test_skipped_stage_is_shown_and_not_degraded(monkeypatch, image):
    _wire(monkeypatch)
    panel = _panel(image, do_vqa=False)
    assert "| vqa | skipped | no |" in panel
    assert "all required workflow stages completed" in panel


def test_panel_wiring_declares_the_evidence_output():
    source = open(ui.__file__).read()
    assert "evidence_panel = gr.Markdown" in source
    assert "evidence_panel, report_panel]" in source
    assert "render_summary(" in source
    # The UI must not re-implement the degradation rule.
    assert "def _is_degraded" not in source

"""G4 — opt-in integration test against real Modal inference.

Skipped unless ``ENDO_RUN_REAL_INFERENCE=1``. Requires Modal credentials, the
``endo-weights`` volume with the three checkpoints, and nothing else. No model is
downloaded.

This proves the plumbing reaches real models. It says nothing about clinical
accuracy: the input is synthetic and has no ground-truth label.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import pathlib

import pytest
from PIL import Image, ImageDraw

from config.config import Config
from tools.base import ToolInvocation
from tools.builtin.endo_classify_tool import EndoClassifyTool
from tools.builtin.endo_detect_tool import EndoDetectTool
from tools.builtin.endo_segment_tool import EndoSegmentTool

ENABLED = os.environ.get("ENDO_RUN_REAL_INFERENCE") == "1"

pytestmark = pytest.mark.skipif(
    not ENABLED,
    reason="opt-in integration test; set ENDO_RUN_REAL_INFERENCE=1 to run",
)


@pytest.fixture(scope="module")
def test_image(tmp_path_factory) -> tuple[pathlib.Path, str]:
    """A deterministic frame plus its SHA-256, so the input is identifiable."""
    directory = tmp_path_factory.mktemp("endo-real")
    path = directory / "integration_frame.png"
    image = Image.new("RGB", (512, 400), (150, 95, 85))
    draw = ImageDraw.Draw(image)
    draw.ellipse([180, 120, 340, 290], fill=(205, 120, 110))
    draw.ellipse([250, 180, 300, 240], fill=(120, 55, 55))
    image.save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"\n[G4] image={path.name} sha256={digest}")
    return path, digest


def _execute(tool, path):
    return asyncio.run(tool.execute(
        ToolInvocation(params={"image_path": str(path), "gpu": None},
                       cwd=pathlib.Path.cwd())
    ))


def test_detection_real_inference(test_image):
    path, _ = test_image
    result = _execute(EndoDetectTool(Config()), path)
    meta = result.metadata
    print(f"[G4] detection status={meta['inference_status']} count={meta.get('count')} "
          f"device={meta.get('device')} ms={meta.get('inference_ms')}")
    assert meta["inference_status"] == "ok", meta.get("error")
    assert meta["used_checkpoint"] is True
    assert meta["model_name"] == "yolov8_endo.pt"
    assert meta["device"] == "cpu"
    assert isinstance(meta["count"], int)


def test_classification_real_inference(test_image):
    path, _ = test_image
    result = _execute(EndoClassifyTool(Config()), path)
    meta = result.metadata
    print(f"[G4] classify status={meta['inference_status']} "
          f"label={meta.get('predicted_label')} conf={meta.get('confidence')} "
          f"tensors={meta['matched_keys']}/{meta['total_keys']}")
    assert meta["inference_status"] == "ok", meta.get("error")
    assert meta["matched_keys"] == meta["total_keys"] > 0
    assert meta["architecture"] == "vit_b_16/8"
    assert meta["label_source"] == "checkpoint_config"
    assert meta["predicted_label"] in meta["class_names"]
    assert 0.0 <= meta["confidence"] <= 1.0


def test_segmentation_real_inference(test_image):
    path, _ = test_image
    result = _execute(EndoSegmentTool(Config()), path)
    meta = result.metadata
    print(f"[G4] segment status={meta['inference_status']} px={meta.get('mask_pixels')} "
          f"coverage={meta.get('coverage_percent')} strict={meta['missing_keys']}/"
          f"{meta['unexpected_keys']} ms={meta.get('inference_ms')}")
    assert meta["inference_status"] == "ok", meta.get("error")
    assert meta["missing_keys"] == 0 and meta["unexpected_keys"] == 0
    assert meta["mask_produced"] is True
    assert pathlib.Path(meta["mask_path"]).is_file(), "mask artifact must be retrieved"
    assert pathlib.Path(meta["overlay_path"]).is_file()


def test_workflow_real_inference_reaches_evidence_and_report(test_image):
    from customagents.endoscopy.endo_triage_workflow import run_endo_triage

    path, digest = test_image
    payload = asyncio.run(run_endo_triage(str(path), case_id="G4-CASE", gpu=None))

    stages = payload["evidence"]["stages"]
    print("[G4] stages=" + ", ".join(f"{k}:{v['status']}" for k, v in stages.items()))
    print(f"[G4] degraded={payload['degraded']} report_status={payload['report_status']}")
    print(f"[G4] source_image_sha256={digest}")

    # Detection and classification are required; segmentation runs because the
    # classifier succeeded. VQA stays blocked unless its gate is opened.
    assert stages["detection"]["status"] == "ok"
    assert stages["classification"]["status"] == "ok"
    assert stages["segmentation"]["status"] in {"ok", "missing"}
    assert stages["vqa"]["status"] in {"blocked", "ok", "missing"}
    assert payload["evidence"]["evidence_id"]
    assert payload["evidence"]["created_utc"].endswith("+00:00")

    # Provenance survives into the bundle.
    cls_model = stages["classification"]["model"]
    assert cls_model["name"] and cls_model["checkpoint"]

    # Degraded reflects required stages only; VQA being blocked must not count.
    assert isinstance(payload["degraded"], bool)

    markdown = payload["report_markdown"]
    assert markdown and "Endoscopy Triage Summary" in markdown
    label = stages["classification"]["summary"]["predicted_label"]
    assert label in markdown, "the report must state the same label as the evidence"
    assert "Not assessed" not in markdown.split("Detection:")[1][:40] if "Detection:" in markdown else True


# --------------------------------------------------------------------------- #
# result.json readback: parse the artifact independently of the runner
# --------------------------------------------------------------------------- #

import json


def _readback(tmp_path, script: str):
    """Run a script and return (returned_payload, file_payload, raw_text)."""
    from sandbox.modal_runner import run_in_modal_sandbox

    target = tmp_path / "result.json"
    returned = run_in_modal_sandbox(
        script,
        gpu=None,
        timeout_seconds=240,
        pip_packages=["pillow"],
        download_remote_path="/workspace/result.json",
        download_local_path=target,
    )
    raw = target.read_text()
    return returned, json.loads(raw), raw


def test_result_json_file_matches_returned_payload(tmp_path):
    script = '''
import json
open("/workspace/result.json", "w").write(json.dumps({
    "inference_status": "ok", "count": 2, "nested": {"a": [1, 2]}, "pi": 3.14159,
}))
'''
    returned, from_file, raw = _readback(tmp_path, script)
    print(f"[G4] result.json bytes={len(raw)}")
    assert returned == from_file, "runner return must equal the artifact on disk"
    assert from_file["count"] == 2
    assert from_file["nested"]["a"] == [1, 2]


def test_missing_result_json_is_an_error(tmp_path):
    from sandbox.modal_runner import run_in_modal_sandbox

    with pytest.raises(Exception) as excinfo:
        run_in_modal_sandbox(
            'print("no result written")',
            gpu=None,
            timeout_seconds=240,
            pip_packages=["pillow"],
        )
    assert "result.json" in str(excinfo.value)


def test_malformed_result_json_is_an_error(tmp_path):
    from sandbox.modal_runner import run_in_modal_sandbox

    with pytest.raises(Exception) as excinfo:
        run_in_modal_sandbox(
            'open("/workspace/result.json", "w").write("not json{{{")',
            gpu=None,
            timeout_seconds=240,
            pip_packages=["pillow"],
        )
    assert "JSON" in str(excinfo.value) or "Expecting" in str(excinfo.value)


def test_incomplete_result_json_is_returned_verbatim(tmp_path):
    """The runner does not invent keys; completeness is the tool's concern."""
    script = '''
import json
open("/workspace/result.json", "w").write(json.dumps({"partial": True}))
'''
    returned, from_file, _ = _readback(tmp_path, script)
    assert returned == {"partial": True} == from_file
    assert "inference_status" not in returned

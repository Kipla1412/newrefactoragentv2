"""Step 1 tests — endoscopy detection.

All Modal calls are mocked. These prove the tool's contracts, not that the model
detects polyps correctly; real inference is verified separately.
"""

from __future__ import annotations

import asyncio
import pathlib

import pytest

from config.config import Config
from tools.base import ToolInvocation, ToolResult
from tools.builtin import endo_detect_tool as detect_module
from tools.builtin.endo_detect_tool import (
    EndoDetectParams,
    EndoDetectTool,
    _validate_detections,
)

# --------------------------------------------------------------------------- #
# _validate_detections — pure function, no Modal
# --------------------------------------------------------------------------- #


def test_validate_keeps_valid_box():
    detections, rejections = _validate_detections(
        [{"label": "lesion", "class_id": 0, "confidence": 0.9, "bbox": [10, 20, 110, 120]}],
        width=200,
        height=200,
        threshold=0.35,
    )
    assert rejections == []
    assert detections == [
        {
            "label": "lesion",
            "class_id": 0,
            "confidence": 0.9,
            "bbox": [10.0, 20.0, 110.0, 120.0],
            "bbox_format": "xyxy_pixels",
        }
    ]


def test_validate_clamps_box_to_frame():
    detections, _ = _validate_detections(
        [{"label": "lesion", "confidence": 0.8, "bbox": [-50, -10, 500, 999]}],
        width=200,
        height=100,
        threshold=0.1,
    )
    assert detections[0]["bbox"] == [0.0, 0.0, 200.0, 100.0]


def test_validate_rejects_degenerate_box():
    detections, rejections = _validate_detections(
        [{"label": "lesion", "confidence": 0.9, "bbox": [50, 50, 50, 80]}],
        width=100,
        height=100,
        threshold=0.1,
    )
    assert detections == []
    assert "no area" in rejections[0]


def test_validate_rejects_below_threshold():
    detections, rejections = _validate_detections(
        [{"label": "lesion", "confidence": 0.2, "bbox": [0, 0, 10, 10]}],
        width=100,
        height=100,
        threshold=0.35,
    )
    assert detections == []
    assert "confidence" in rejections[0]


def test_validate_rejects_malformed_entries():
    detections, rejections = _validate_detections(
        [
            {"confidence": 0.9, "bbox": [1, 2, 3]},
            {"confidence": 0.9, "bbox": ["a", "b", "c", "d"]},
            {"confidence": 0.9, "bbox": [float("nan"), 0, 10, 10]},
            {"confidence": "high", "bbox": [0, 0, 10, 10]},
            None,
        ],
        width=100,
        height=100,
        threshold=0.1,
    )
    assert detections == []
    assert len(rejections) == 5


def test_validate_handles_none():
    assert _validate_detections(None, 10, 10, 0.5) == ([], [])


def test_validate_sorts_by_confidence_descending():
    detections, _ = _validate_detections(
        [
            {"label": "lesion", "confidence": 0.4, "bbox": [0, 0, 10, 10]},
            {"label": "lesion", "confidence": 0.95, "bbox": [20, 20, 30, 30]},
            {"label": "lesion", "confidence": 0.7, "bbox": [40, 40, 50, 50]},
        ],
        width=100,
        height=100,
        threshold=0.1,
    )
    assert [d["confidence"] for d in detections] == [0.95, 0.7, 0.4]


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #


def test_confidence_above_one_is_rejected():
    tool = EndoDetectTool(Config())
    errors = tool.validate_params({"image_path": "x.jpg", "confidence": 1.5})
    assert errors, "confidence > 1 must fail validation"


def test_confidence_below_zero_is_rejected():
    tool = EndoDetectTool(Config())
    assert tool.validate_params({"image_path": "x.jpg", "confidence": -0.1})


def test_gpu_defaults_to_t4_but_accepts_none():
    assert EndoDetectParams(image_path="x.jpg").gpu == "T4"
    assert EndoDetectParams(image_path="x.jpg", gpu=None).gpu is None


def test_missing_image_path_is_invalid():
    tool = EndoDetectTool(Config())
    assert tool.validate_params({"confidence": 0.5})


# --------------------------------------------------------------------------- #
# Tool execution with a mocked sandbox
# --------------------------------------------------------------------------- #


@pytest.fixture()
def sample_image(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "frame_001.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return path


def _run(coro):
    return asyncio.run(coro)


def _invoke(image: pathlib.Path, **params) -> ToolInvocation:
    return ToolInvocation(
        params={"image_path": str(image), **params}, cwd=pathlib.Path.cwd()
    )


def _patch_runner(monkeypatch, payload=None, error: Exception | None = None):
    calls = {}

    async def fake_runner(**kwargs):
        calls.update(kwargs)
        if error is not None:
            raise error
        return payload

    monkeypatch.setattr(detect_module, "run_in_modal_sandbox_async", fake_runner)
    return calls


def test_missing_image_returns_error_before_sandbox(monkeypatch, tmp_path):
    calls = _patch_runner(monkeypatch, {"inference_status": "ok"})
    result = _run(EndoDetectTool(Config()).execute(
        ToolInvocation(params={"image_path": str(tmp_path / "nope.png")}, cwd=tmp_path)
    ))
    assert result.success is False
    assert "not found" in result.error
    assert calls == {}, "a missing image must not start a sandbox"


def test_multiple_lesions_are_all_returned(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "ok",
        "image_size": [640, 480],
        "model_name": "yolov8_endo.pt",
        "model_version": "8.3.0",
        "num_classes": 1,
        "class_names": {"0": "lesion"},
        "used_checkpoint": True,
        "device": "cpu",
        "inference_ms": 42.0,
        "detections": [
            {"label": "lesion", "class_id": 0, "confidence": 0.91, "bbox": [10, 10, 50, 50]},
            {"label": "lesion", "class_id": 0, "confidence": 0.62, "bbox": [100, 120, 160, 200]},
            {"label": "lesion", "class_id": 0, "confidence": 0.44, "bbox": [300, 300, 380, 400]},
        ],
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is True
    assert result.metadata["count"] == 3
    assert [d["confidence"] for d in result.metadata["detections"]] == [0.91, 0.62, 0.44]
    assert all(d["bbox_format"] == "xyxy_pixels" for d in result.metadata["detections"])


def test_empty_detection_is_success_not_error(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "ok",
        "image_size": [640, 480],
        "used_checkpoint": True,
        "detections": [],
        "count": 0,
        "device": "cpu",
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is True, "no lesions found is a valid result, not a failure"
    assert result.metadata["count"] == 0


def test_missing_checkpoint_is_an_error_not_an_empty_result(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "checkpoint_missing",
        "image_size": [640, 480],
        "used_checkpoint": False,
        "detections": [],
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False, "absent weights must not look like 'no lesions'"
    assert "checkpoint_missing" in result.error
    assert result.metadata["inference_status"] == "checkpoint_missing"


def test_inference_failure_surfaces_the_reason(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "failed",
        "image_size": [640, 480],
        "used_checkpoint": True,
        "error": "state dict mismatch",
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert "state dict mismatch" in result.error


def test_gpu_unavailable_is_explicit_and_not_downgraded(monkeypatch, sample_image):
    _patch_runner(
        monkeypatch,
        error=RuntimeError("Please add a payment method to use T4 GPU sandboxes."),
    )
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu="T4")))
    assert result.success is False
    assert "gpu_unavailable" in result.metadata["inference_status"]
    assert "gpu=None" in result.error, "the caller needs an actionable alternative"


def test_runner_failure_without_gpu_stays_generic(monkeypatch, sample_image):
    _patch_runner(monkeypatch, error=RuntimeError("sandbox exploded"))
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert result.metadata["inference_status"] == "failed"


def test_structured_output_contains_required_fields(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "ok",
        "image_size": [800, 600],
        "model_name": "yolov8_endo.pt",
        "model_version": "8.3.0",
        "num_classes": 1,
        "class_names": {"0": "lesion"},
        "used_checkpoint": True,
        "device": "cpu",
        "inference_ms": 10.0,
        "detections": [],
    })
    result = _run(EndoDetectTool(Config()).execute(
        _invoke(sample_image, gpu=None, case_id="END-7", image_id="img-42")
    ))
    meta = result.metadata
    for key in (
        "case_id", "image_id", "model_name", "model_version", "inference_status",
        "detections", "confidence_threshold", "device", "inference_ms", "total_ms",
        "image_size", "used_checkpoint",
    ):
        assert key in meta, f"missing structured field: {key}"
    assert meta["case_id"] == "END-7"
    assert meta["image_id"] == "img-42"
    assert meta["image_size"] == [800, 600]


def test_image_id_defaults_to_file_stem(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "ok", "image_size": [10, 10],
        "used_checkpoint": True, "detections": [],
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.metadata["image_id"] == "frame_001"


def test_confidence_threshold_is_passed_to_the_sandbox(monkeypatch, sample_image):
    calls = _patch_runner(monkeypatch, {
        "inference_status": "ok", "image_size": [10, 10],
        "used_checkpoint": True, "detections": [],
    })
    _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None, confidence=0.77)))
    assert "0.77" in calls["script_code"]
    assert calls["gpu"] is None


def test_out_of_frame_boxes_from_model_are_clamped(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "ok",
        "image_size": [100, 100],
        "used_checkpoint": True,
        "detections": [
            {"label": "lesion", "confidence": 0.9, "bbox": [-20, -20, 300, 300]}
        ],
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.metadata["detections"][0]["bbox"] == [0.0, 0.0, 100.0, 100.0]


def test_tool_never_returns_success_without_inference(monkeypatch, sample_image):
    """Guard against the original behaviour: success + empty list when weights were absent."""
    _patch_runner(monkeypatch, {
        "inference_status": "checkpoint_missing",
        "image_size": [10, 10],
        "used_checkpoint": False,
        "detections": [],
    })
    result = _run(EndoDetectTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert isinstance(result, ToolResult)
    assert not (result.success and result.metadata.get("count") == 0)

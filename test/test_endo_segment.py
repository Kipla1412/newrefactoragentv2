"""Step 1–2 tests — segmentation mask statistics and failure states.

No Modal calls, no model. The statistics function is pure, and every tool status
path is exercised with a mocked sandbox so that "no mask" can never look like a
successful empty prediction.
"""

from __future__ import annotations

import asyncio
import pathlib

import numpy as np
import pytest

from config.config import Config
from tools.base import ToolInvocation
from tools.builtin import endo_segment_tool as segment_module
from tools.builtin.endo_segment_tool import (
    EndoSegmentParams,
    EndoSegmentTool,
    _count_regions,
    _mask_stats,
)

# --------------------------------------------------------------------------- #
# _mask_stats — pure
# --------------------------------------------------------------------------- #


def test_empty_mask_reports_zero_and_no_bbox():
    stats = _mask_stats(np.zeros((10, 10), dtype=np.uint8))
    assert stats["mask_pixels"] == 0
    assert stats["coverage_percent"] == 0.0
    assert stats["mask_bbox"] is None
    assert stats["num_regions"] == 0
    assert stats["mask_size"] == [10, 10]


def test_none_mask_is_safe():
    assert _mask_stats(None) == {
        "mask_pixels": 0,
        "coverage_percent": 0.0,
        "mask_bbox": None,
        "num_regions": 0,
        "mask_size": None,
    }


def test_single_region_statistics():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 1  # 3 rows x 4 cols = 12 px
    stats = _mask_stats(mask)
    assert stats["mask_pixels"] == 12
    assert stats["coverage_percent"] == 12.0
    assert stats["mask_bbox"] == [3, 2, 6, 4]
    assert stats["num_regions"] == 1


def test_two_disjoint_regions_are_counted_separately():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    mask[6:8, 6:8] = 1
    stats = _mask_stats(mask)
    assert stats["mask_pixels"] == 8
    assert stats["num_regions"] == 2
    # Bounding box spans both regions.
    assert stats["mask_bbox"] == [0, 0, 7, 7]


def test_crop_offset_is_applied_to_bbox():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    stats = _mask_stats(mask, crop_offset=(100, 200))
    assert stats["mask_bbox"] == [101, 201, 102, 202]


def test_non_boolean_values_count_as_lesion():
    mask = np.array([[0, 255], [0, 0]], dtype=np.uint8)
    assert _mask_stats(mask)["mask_pixels"] == 1


@pytest.mark.parametrize("bad", ["not a mask", 5, np.zeros((3, 3, 3)), np.array([])])
def test_malformed_masks_return_empty_stats(bad):
    stats = _mask_stats(bad)
    assert stats["mask_pixels"] == 0
    assert stats["mask_bbox"] is None


def test_count_regions_uses_four_connectivity():
    diagonal = np.array([[1, 0], [0, 1]], dtype=bool)
    assert _count_regions(diagonal) == 2


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


def test_defaults_are_the_cmunext_checkpoint():
    params = EndoSegmentParams(image_path="x.jpg")
    assert params.weight_path == "/weights/KvasirSEG.pth"
    assert params.threshold == 0.5


# --------------------------------------------------------------------------- #
# Tool status handling — mocked sandbox
# --------------------------------------------------------------------------- #


@pytest.fixture()
def sample_image(tmp_path: pathlib.Path) -> pathlib.Path:
    """A genuine PNG: the tool now validates the image locally before a sandbox."""
    from PIL import Image

    path = tmp_path / "frame_02.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
    return path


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

    monkeypatch.setattr(segment_module, "run_in_modal_sandbox_async", fake_runner)
    return calls


BASE = {"image_size": [640, 480], "cropped_size": [640, 480], "crop_offset": [0, 0]}


def test_missing_image_does_not_start_a_sandbox(monkeypatch, tmp_path):
    calls = _patch_runner(monkeypatch, {})
    result = asyncio.run(EndoSegmentTool(Config()).execute(
        ToolInvocation(params={"image_path": str(tmp_path / "nope.png")}, cwd=tmp_path)
    ))
    assert result.success is False
    assert calls == {}


def test_checkpoint_missing_is_an_error(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "checkpoint_missing",
        "weights_present": False, "config_present": False, "mask_produced": False,
        "error": "no checkpoint at /weights/uniendo_seg.pt",
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert "checkpoint_missing" in result.error
    assert result.metadata["mask_produced"] is False


def test_config_missing_is_an_error(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "config_missing",
        "weights_present": True, "config_present": False, "mask_produced": False,
        "error": "no architecture config",
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert "config_missing" in result.error


def test_no_integrated_model_never_reports_success(monkeypatch, sample_image):
    """Artifacts present but no inference wired: must fail, not emit a zero mask."""
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "failed",
        "weights_present": True, "config_present": True, "mask_produced": False,
        "error": "segmentation model not integrated",
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert result.metadata["inference_status"] == "failed"
    assert result.metadata["mask_produced"] is False


def test_all_zero_mask_is_never_a_success(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "checkpoint_missing",
        "weights_present": False, "config_present": False, "mask_produced": False,
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.metadata["mask_pixels"] == 0
    assert result.success is False, "0 px must not be presented as a negative finding"


def test_gpu_unavailable_is_explicit(monkeypatch, sample_image):
    _patch_runner(monkeypatch, error=RuntimeError("Please add a payment method to use T4 GPU sandboxes."))
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu="T4")))
    assert result.success is False
    assert result.metadata["inference_status"] == "gpu_unavailable"


def test_structured_fields_present(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "checkpoint_missing",
        "weights_present": False, "config_present": False, "mask_produced": False,
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(
        _invoke(sample_image, gpu=None, case_id="END-3", image_id="img-9")
    ))
    meta = result.metadata
    for key in ("case_id", "image_id", "inference_status",
                "mask_produced", "crop_offset", "cropped_size"):
        assert key in meta, key
    assert meta["case_id"] == "END-3"
    assert meta["image_id"] == "img-9"


def test_crop_geometry_is_reported(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "image_size": [640, 480], "cropped_size": [300, 200], "crop_offset": [100, 50],
        "inference_status": "checkpoint_missing",
        "weights_present": False, "config_present": False, "mask_produced": False,
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(
        _invoke(sample_image, gpu=None, bbox=[100, 50, 400, 250])
    ))
    assert result.metadata["crop_offset"] == [100, 50]
    assert result.metadata["cropped_size"] == [300, 200]


def test_invalid_image_is_rejected_without_starting_a_sandbox(monkeypatch, tmp_path):
    """A non-image file must fail before any sandbox is created."""
    calls = _patch_runner(monkeypatch, {})
    bad = tmp_path / "not_an_image.jpg"
    bad.write_bytes(b"definitely not an image")
    result = asyncio.run(EndoSegmentTool(Config()).execute(
        ToolInvocation(params={"image_path": str(bad)}, cwd=tmp_path)
    ))
    assert result.success is False
    assert result.metadata["inference_status"] == "invalid_input"
    assert calls == {}


def test_missing_checkpoint_status_is_reported_verbatim(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        **BASE, "inference_status": "checkpoint_missing",
        "mask_produced": False, "error": None,
    })
    result = asyncio.run(EndoSegmentTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert result.metadata["inference_status"] == "checkpoint_missing"
    assert result.metadata["mask_produced"] is False


# --------------------------------------------------------------------------- #
# Artifact isolation — one run must never overwrite another's artifacts
# --------------------------------------------------------------------------- #


def _artifact_runner(monkeypatch, payload, mask_pixels: int):
    """Fake runner that honours the download path, like the real runner does."""
    import numpy as np

    calls = []

    async def fake_runner(**kwargs):
        calls.append(kwargs)
        target = kwargs.get("download_local_path")
        if target:
            path = pathlib.Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            mask = np.zeros((4, 4), dtype=np.uint8)
            mask.flat[:mask_pixels] = 1
            np.savez(
                path,
                mask=mask,
                overlay=np.zeros((4, 4, 3), dtype=np.uint8),
                prob=np.zeros((4, 4), dtype=np.float32),
            )
        return payload

    monkeypatch.setattr(segment_module, "run_in_modal_sandbox_async", fake_runner)
    return calls


_OK = {
    "inference_status": "ok", "mask_produced": True, "image_size": [8, 8],
    "cropped_size": [8, 8], "crop_offset": [0, 0], "threshold": 0.5,
    "missing_keys": 0, "unexpected_keys": 0, "parameters": 3149185,
}


def test_repeated_successful_runs_do_not_share_artifacts(monkeypatch, sample_image, tmp_path):
    _artifact_runner(monkeypatch, dict(_OK), mask_pixels=6)
    tool = EndoSegmentTool(Config())
    params = {
        "image_path": str(sample_image),
        "gpu": None,
        "image_id": "same-image",
        "output_dir": str(tmp_path),
    }

    first = asyncio.run(tool.execute(ToolInvocation(params=dict(params), cwd=tmp_path)))
    second = asyncio.run(tool.execute(ToolInvocation(params=dict(params), cwd=tmp_path)))

    assert first.success and second.success
    assert first.metadata["run_id"] != second.metadata["run_id"], "each run needs its own id"
    for result in (first, second):
        assert pathlib.Path(result.metadata["mask_path"]).is_file()
        assert pathlib.Path(result.metadata["overlay_path"]).is_file()
    assert first.metadata["mask_path"] != second.metadata["mask_path"]


def test_failed_run_does_not_overwrite_a_successful_run(monkeypatch, sample_image, tmp_path):
    # 1) success
    _artifact_runner(monkeypatch, dict(_OK), mask_pixels=6)
    tool = EndoSegmentTool(Config())
    params = {
        "image_path": str(sample_image),
        "gpu": None,
        "image_id": "same-image",
        "output_dir": str(tmp_path),
    }
    ok = asyncio.run(tool.execute(ToolInvocation(params=dict(params), cwd=tmp_path)))
    assert ok.success
    keep_mask = pathlib.Path(ok.metadata["mask_path"])
    keep_overlay = pathlib.Path(ok.metadata["overlay_path"])
    before = (keep_mask.stat().st_size, keep_overlay.stat().st_size)

    # 2) same image, failed inference for the same image_id
    _artifact_runner(
        monkeypatch,
        {"inference_status": "checkpoint_missing", "mask_produced": False,
         "image_size": [8, 8], "cropped_size": [8, 8], "crop_offset": [0, 0]},
        mask_pixels=0,
    )
    failed = asyncio.run(tool.execute(ToolInvocation(
        params={**params, "weight_path": "/weights/missing.pth"}, cwd=tmp_path
    )))

    assert failed.success is False
    assert failed.metadata["run_id"] != ok.metadata["run_id"]
    assert keep_mask.is_file() and keep_overlay.is_file(), "successful artifacts must survive"
    assert (keep_mask.stat().st_size, keep_overlay.stat().st_size) == before


def test_run_id_is_unique_per_execution(monkeypatch, sample_image, tmp_path):
    _artifact_runner(monkeypatch, dict(_OK), mask_pixels=1)
    tool = EndoSegmentTool(Config())
    ids = {
        asyncio.run(tool.execute(ToolInvocation(
            params={"image_path": str(sample_image), "gpu": None, "output_dir": str(tmp_path)},
            cwd=tmp_path,
        ))).metadata["run_id"]
        for _ in range(5)
    }
    assert len(ids) == 5

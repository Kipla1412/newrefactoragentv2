"""Endoscopy lesion segmentation — CMUNeXt inference.

Architecture: the MIT-licensed CMUNeXt definition vendored at
``sandbox/models/cmunext.py``. Verified against ``/weights/KvasirSEG.pth``:
``strict=True`` load, 0 missing / 0 unexpected, 3,149,185 parameters, default
variant (dims 16/32/128/160/256, depths 1/1/1/3/1).

**UNVERIFIED:** preprocessing. Upstream reads images with ``cv2.imread`` (BGR)
and divides by 255 a second time after albumentations ``Normalize``. This tool
uses RGB + single ``/255`` + ImageNet normalisation, which has not been shown to
match the training distribution. Mask quality is therefore unestablished.

**Threshold 0.5 is a project-level choice**, not a checkpoint setting, and is a
parameter so it can change without code edits.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from config.config import Config
from sandbox.modal_runner import run_in_modal_sandbox_async
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult

DEFAULT_WEIGHT_PATH = "/weights/KvasirSEG.pth"
DEFAULT_THRESHOLD = 0.5

PREPROCESSING = (
    "RGB, resize 256x256 (bilinear stretch), ToTensor /255, Normalize(mean=[0.485,"
    "0.456,0.406], std=[0.229,0.224,0.225]) — UNVERIFIED against upstream "
    "(upstream uses BGR and a second /255)"
)


class EndoSegmentParams(BaseModel):
    gpu: str | None = Field(
        default="T4",
        description="Modal GPU type, e.g. 'T4'. Pass None to run on CPU (no GPU billing).",
    )
    image_path: str = Field(..., description="Local path to the endoscopy image")
    bbox: list[int] | None = Field(
        default=None, description="Optional bounding box [x1, y1, x2, y2] to segment within"
    )
    weight_path: str = Field(
        default=DEFAULT_WEIGHT_PATH, description="CMUNeXt checkpoint inside the volume"
    )
    threshold: float = Field(
        default=DEFAULT_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Probability threshold for the mask. Project choice; the checkpoint stores none.",
    )
    output_dir: str = Field(
        default="/tmp/endo_segment", description="Local directory for the mask and overlay"
    )
    case_id: str | None = Field(default=None, description="Optional case identifier")
    image_id: str | None = Field(default=None, description="Default image id is the file stem")


def _count_regions(binary: np.ndarray) -> int:
    """Count 4-connected regions of non-zero pixels, without scipy/skimage."""
    height, width = binary.shape
    visited = np.zeros((height, width), dtype=bool)
    regions = 0
    for y in range(height):
        for x in range(width):
            if not binary[y, x] or visited[y, x]:
                continue
            regions += 1
            stack = [(y, x)]
            visited[y, x] = True
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and binary[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    return regions


def _mask_stats(mask: Any, crop_offset: tuple[int, int] | list[int] = (0, 0)) -> dict[str, Any]:
    """Statistics for a mask, in original-image coordinates.

    Pure and total: malformed input yields the empty-mask result rather than
    raising, because this runs on model output. No minimum-region-area filter is
    applied — that would change the meaning of ``num_regions`` without basis.
    """
    empty = {
        "mask_pixels": 0,
        "coverage_percent": 0.0,
        "mask_bbox": None,
        "num_regions": 0,
        "mask_size": None,
    }
    if mask is None:
        return empty
    try:
        array = np.asarray(mask)
    except Exception:
        return empty
    if array.ndim != 2 or array.size == 0:
        return empty
    try:
        binary = array > 0
    except Exception:
        return empty

    height, width = binary.shape
    mask_pixels = int(np.count_nonzero(binary))
    if mask_pixels == 0:
        return {**empty, "mask_size": [int(width), int(height)]}

    ys, xs = np.nonzero(binary)
    offset_x, offset_y = (
        (int(crop_offset[0]), int(crop_offset[1]))
        if crop_offset is not None and len(crop_offset) >= 2
        else (0, 0)
    )
    return {
        "mask_pixels": mask_pixels,
        "coverage_percent": round(mask_pixels / float(width * height) * 100.0, 3),
        "mask_bbox": [
            int(xs.min()) + offset_x,
            int(ys.min()) + offset_y,
            int(xs.max()) + offset_x,
            int(ys.max()) + offset_y,
        ],
        "num_regions": _count_regions(binary),
        "mask_size": [int(width), int(height)],
    }


def _model_source() -> str:
    """The vendored CMUNeXt definition, inlined into the sandbox script."""
    path = Path(__file__).resolve().parents[2] / "sandbox" / "models" / "cmunext.py"
    if not path.is_file():
        raise RuntimeError(f"Vendored CMUNeXt source is missing: {path}")
    return path.read_text()


def _build_segment_script(bbox: list[int] | None, weight_path: str, threshold: float) -> str:
    """Sandbox script: real inference, real mask, explicit failure status."""
    return _model_source() + f"""

import json
import os
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

BBOX = {bbox!r}
WEIGHT_PATH = {weight_path!r}
THRESHOLD = {float(threshold)!r}
PREPROCESSING = {PREPROCESSING!r}

started = time.perf_counter()

payload = {{
    "inference_status": "checkpoint_missing",
    "error": None,
    "model_name": os.path.basename(WEIGHT_PATH) if WEIGHT_PATH else None,
    "weight_path": WEIGHT_PATH,
    "threshold": THRESHOLD,
    "preprocessing": PREPROCESSING,
    "preprocessing_verified": False,
    "parameters": 0,
    "missing_keys": 0,
    "unexpected_keys": 0,
    "checkpoint_epoch": None,
    "device": "unavailable",
    "inference_ms": 0.0,
    "mask_shape": None,
    "mask_produced": False,
    "prob_min": None,
    "prob_max": None,
    "image_size": None,
    "cropped_size": None,
    "crop_offset": [0, 0],
}}

img = Image.open("/workspace/input.jpg").convert("RGB")
width, height = img.size
payload["image_size"] = [width, height]
payload["cropped_size"] = [width, height]

if BBOX is not None and len(BBOX) == 4:
    x1 = max(0, min(int(BBOX[0]), width - 1))
    y1 = max(0, min(int(BBOX[1]), height - 1))
    x2 = max(x1 + 1, min(int(BBOX[2]), width))
    y2 = max(y1 + 1, min(int(BBOX[3]), height))
    img = img.crop((x1, y1, x2, y2))
    payload["cropped_size"] = [x2 - x1, y2 - y1]
    payload["crop_offset"] = [x1, y1]

if WEIGHT_PATH and os.path.isfile(WEIGHT_PATH):
    payload["inference_status"] = "ok"
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload["device"] = str(device)

        checkpoint = torch.load(WEIGHT_PATH, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        payload["checkpoint_epoch"] = (
            checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
        )

        model = CMUNeXt(input_channel=3, num_classes=1,
                        dims=[16, 32, 128, 160, 256], depths=[1, 1, 1, 3, 1])
        result = model.load_state_dict(state, strict=True)
        payload["missing_keys"] = len(result.missing_keys)
        payload["unexpected_keys"] = len(result.unexpected_keys)
        payload["parameters"] = int(sum(p.numel() for p in model.parameters()))
        model.eval()
        model = model.to(device)

        prepare = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor = prepare(img).unsqueeze(0).to(device)

        inference_started = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
        payload["inference_ms"] = round((time.perf_counter() - inference_started) * 1000, 2)

        prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
        mask = (prob >= THRESHOLD).astype(np.uint8)

        payload["prob_min"] = round(float(prob.min()), 4)
        payload["prob_max"] = round(float(prob.max()), 4)
        payload["mask_shape"] = list(mask.shape)
        payload["mask_produced"] = True

        np.save("/workspace/mask.npy", mask)

        base = np.asarray(img.resize((256, 256)), dtype=np.uint8).copy()
        overlay = base.copy()
        overlay[mask > 0] = (
            overlay[mask > 0] * 0.5 + np.array([255, 0, 0]) * 0.5
        ).astype(np.uint8)
        np.savez("/workspace/artifacts.npz", mask=mask, overlay=overlay,
                 prob=prob.astype(np.float32))
    except Exception as exc:
        payload["inference_status"] = "failed"
        payload["mask_produced"] = False
        payload["error"] = str(exc)

# Always emit the artifact bundle: when inference did not run the mask is empty,
# but "no mask" must be reported as a status, not as a download failure.
if not os.path.isfile("/workspace/artifacts.npz"):
    np.savez(
        "/workspace/artifacts.npz",
        mask=np.zeros((256, 256), dtype=np.uint8),
        overlay=np.zeros((256, 256, 3), dtype=np.uint8),
        prob=np.zeros((256, 256), dtype=np.float32),
    )

payload["total_ms"] = round((time.perf_counter() - started) * 1000, 2)

with open("/workspace/result.json", "w") as handle:
    json.dump(payload, handle)
"""


def _is_gpu_unavailable(message: str) -> bool:
    """Whether a Modal error means the requested accelerator is not available."""
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in ("payment method", "gpu", "accelerator", "insufficient", "quota")
    )


class EndoSegmentTool(Tool):
    name = "endo_segment"
    description = (
        "Segment the lesion in an endoscopy image with CMUNeXt inside an isolated "
        "Modal sandbox and return the binary mask, coverage statistics and an "
        "overlay image. Preprocessing and segmentation quality are unvalidated."
    )
    kind = ToolKind.READ
    schema = EndoSegmentParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoSegmentParams(**invocation.params)
        img_path = Path(params.image_path)
        image_id = params.image_id or img_path.stem
        # Every execution owns its artifacts: a failed run for the same image must
        # never overwrite a successful run's mask, overlay or bundle.
        run_id = uuid.uuid4().hex[:12]

        if not img_path.is_file():
            return ToolResult.error_result(
                f"Image file not found: {params.image_path}",
                metadata={"inference_status": "invalid_input"},
            )

        try:
            with Image.open(img_path) as probe:
                probe.verify()
        except Exception as exc:
            return ToolResult.error_result(
                f"Not a readable image: {params.image_path} ({exc})",
                metadata={"inference_status": "invalid_input"},
            )

        try:
            script_code = _build_segment_script(params.bbox, params.weight_path, params.threshold)
        except RuntimeError as exc:
            return ToolResult.error_result(str(exc), metadata={"inference_status": "failed"})

        output_dir = Path(params.output_dir)
        artifacts_path = output_dir / f"{image_id}_{run_id}_artifacts.npz"

        try:
            data: dict[str, Any] = await run_in_modal_sandbox_async(
                script_code=script_code,
                image_path=img_path,
                remote_image_name="input.jpg",
                gpu=params.gpu,
                pip_packages=["torch", "torchvision", "numpy", "pillow"],
                download_remote_path="/workspace/artifacts.npz",
                download_local_path=artifacts_path,
            )
        except Exception as exc:
            message = str(exc)
            if params.gpu and _is_gpu_unavailable(message):
                return ToolResult.error_result(
                    f"Requested GPU '{params.gpu}' is unavailable: {message}. "
                    "Retry with gpu=None to run on CPU.",
                    metadata={
                        "image_path": str(img_path),
                        "inference_status": "gpu_unavailable",
                        "requested_gpu": params.gpu,
                    },
                )
            return ToolResult.error_result(
                f"EndoSegmentTool failed: {message}",
                metadata={
                    "image_path": str(img_path),
                    "inference_status": "failed",
                    "error": message,
                },
            )

        status = str(data.get("inference_status") or "failed")
        metadata: dict[str, Any] = {
            "image_path": str(img_path),
            "image_id": image_id,
            "run_id": run_id,
            "case_id": params.case_id,
            "bbox": params.bbox,
            "inference_status": status,
            "model_name": data.get("model_name"),
            "weight_path": params.weight_path,
            "checkpoint_epoch": data.get("checkpoint_epoch"),
            "parameters": data.get("parameters") or 0,
            "missing_keys": data.get("missing_keys") or 0,
            "unexpected_keys": data.get("unexpected_keys") or 0,
            "threshold": data.get("threshold", params.threshold),
            "threshold_source": "project_choice",
            "preprocessing": data.get("preprocessing"),
            "preprocessing_verified": bool(data.get("preprocessing_verified")),
            "device": data.get("device"),
            "inference_ms": data.get("inference_ms"),
            "total_ms": data.get("total_ms"),
            "mask_produced": bool(data.get("mask_produced")),
            "mask_shape": data.get("mask_shape"),
            "prob_min": data.get("prob_min"),
            "prob_max": data.get("prob_max"),
            "crop_offset": data.get("crop_offset"),
            "image_size": data.get("image_size"),
            "cropped_size": data.get("cropped_size"),
            "mask_path": None,
            "overlay_path": None,
            **_mask_stats(None),
        }

        if status != "ok" or not metadata["mask_produced"]:
            detail = data.get("error") or "inference did not produce a mask"
            metadata["error"] = detail
            return ToolResult.error_result(
                f"Segmentation unavailable ({status}): {detail}", metadata=metadata
            )

        if not artifacts_path.is_file():
            metadata["inference_status"] = "failed"
            metadata["error"] = "sandbox reported a mask but artifacts were not retrieved"
            return ToolResult.error_result(
                "Segmentation failed: artifacts were not downloaded", metadata=metadata
            )

        try:
            with np.load(artifacts_path) as artifacts:
                mask = artifacts["mask"]
                overlay = artifacts["overlay"]
        except Exception as exc:
            metadata["inference_status"] = "failed"
            metadata["error"] = f"could not read artifacts: {exc}"
            return ToolResult.error_result(
                f"Segmentation failed: {metadata['error']}", metadata=metadata
            )

        mask_path = output_dir / f"{image_id}_{run_id}_mask.npy"
        overlay_path = output_dir / f"{image_id}_{run_id}_overlay.png"
        try:
            np.save(mask_path, mask)
            Image.fromarray(overlay).save(overlay_path)
        except Exception as exc:
            metadata["inference_status"] = "failed"
            metadata["error"] = f"could not write outputs: {exc}"
            return ToolResult.error_result(
                f"Segmentation failed: {metadata['error']}", metadata=metadata
            )

        metadata.update(_mask_stats(mask, data.get("crop_offset") or (0, 0)))
        metadata["mask_path"] = str(mask_path)
        metadata["overlay_path"] = str(overlay_path)

        summary = (
            f"Model: {metadata['model_name']} (epoch {metadata['checkpoint_epoch']}, "
            f"{metadata['parameters']:,} params, strict {metadata['missing_keys']} missing/"
            f"{metadata['unexpected_keys']} unexpected)\n"
            f"Mask: {metadata['mask_pixels']} px, {metadata['coverage_percent']}% coverage, "
            f"{metadata['num_regions']} region(s), bbox {metadata['mask_bbox']}\n"
            f"Threshold: {metadata['threshold']} (project choice) | "
            f"Device: {metadata['device']} | Inference: {metadata['inference_ms']} ms\n"
            f"Preprocessing: {metadata['preprocessing']}\n"
            f"Mask saved: {mask_path}\nOverlay saved: {overlay_path}"
        )
        return ToolResult.success_result(summary, metadata=metadata)

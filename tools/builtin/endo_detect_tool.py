from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config.config import Config
from sandbox.modal_runner import run_in_modal_sandbox_async
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult

#: Default checkpoint inside the mounted Modal volume.
DEFAULT_WEIGHT_PATH = "/weights/yolov8_endo.pt"


class EndoDetectParams(BaseModel):
    gpu: str | None = Field(
        default="T4",
        description="Modal GPU type, e.g. 'T4'. Pass None to run on CPU (no GPU billing).",
    )
    image_path: str = Field(
        ...,
        description="Local path to the endoscopy image (JPG or PNG)",
    )
    confidence: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for keeping detected lesions",
    )
    weight_path: str = Field(
        default=DEFAULT_WEIGHT_PATH,
        description="Detection checkpoint inside the mounted Modal volume at /weights",
    )
    case_id: str | None = Field(
        default=None,
        description="Optional case identifier, echoed into the structured result",
    )
    image_id: str | None = Field(
        default=None,
        description="Optional image identifier. Defaults to the image file stem.",
    )


def _build_detect_script(confidence: float, weight_path: str) -> str:
    """Sandbox script.

    Reports ``inference_status`` so the caller can distinguish three genuinely
    different outcomes that used to collapse into one:

    * ``ok`` — the model ran and produced a (possibly empty) detection list
    * ``checkpoint_missing`` — no weights at the path; no inference happened
    * ``failed`` — weights exist but loading or inference raised

    Returning an empty list for the last two would be indistinguishable from a
    genuine "no lesions", which is exactly the fabrication this tool must avoid.
    """
    return f"""
import json
import os
import time

import torch
from PIL import Image

CONF_THRESH = {confidence!r}
WEIGHT_PATH = {weight_path!r}

started = time.perf_counter()

img = Image.open("/workspace/input.jpg").convert("RGB")
width, height = img.size

payload = {{
    "image_size": [width, height],
    "confidence_threshold": CONF_THRESH,
    "weight_path": WEIGHT_PATH,
    "model_name": os.path.basename(WEIGHT_PATH) if WEIGHT_PATH else None,
    "model_version": None,
    "num_classes": 0,
    "class_names": {{}},
    "detections": [],
    "count": 0,
    "used_checkpoint": False,
    "inference_status": "checkpoint_missing",
    "device": "unavailable",
    "inference_ms": 0.0,
    "error": None,
}}

if WEIGHT_PATH and os.path.isfile(WEIGHT_PATH):
    payload["used_checkpoint"] = True
    try:
        from ultralytics import YOLO

        device = "cuda" if torch.cuda.is_available() else "cpu"
        payload["device"] = device

        model = YOLO(WEIGHT_PATH)
        names = {{
            int(key): str(value)
            for key, value in dict(getattr(model, "names", None) or {{}}).items()
        }}
        payload["class_names"] = {{str(key): value for key, value in names.items()}}
        payload["num_classes"] = int(getattr(model, "nc", 0) or len(names))

        ckpt = getattr(model, "ckpt", None) or {{}}
        payload["model_version"] = str(ckpt.get("version") or "unknown")

        inference_started = time.perf_counter()
        results = model.predict(
            source="/workspace/input.jpg",
            conf=CONF_THRESH,
            device=device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - inference_started) * 1000

        raw = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                raw.append({{
                    "label": names.get(class_id, "class_" + str(class_id)),
                    "class_id": class_id,
                    "confidence": float(box.conf[0].item()),
                    "bbox": [x1, y1, x2, y2],
                }})

        payload["detections"] = raw
        payload["count"] = len(raw)
        payload["inference_ms"] = round(inference_ms, 2)
        payload["inference_status"] = "ok"
    except Exception as exc:
        payload["inference_status"] = "failed"
        payload["error"] = str(exc)

payload["total_ms"] = round((time.perf_counter() - started) * 1000, 2)

with open("/workspace/result.json", "w") as handle:
    json.dump(payload, handle)
"""


def _validate_detections(
    raw: list[dict[str, Any]] | None,
    width: int,
    height: int,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Clamp, filter and re-score model output.

    A detector can emit boxes outside the frame, inverted corners, NaN
    confidences, or scores below the requested threshold. Anything that cannot
    be repaired is dropped and reported rather than passed on, so downstream
    cropping can never receive an invalid region.

    Args:
        raw: Detection entries as produced inside the sandbox.
        width: Original image width.
        height: Original image height.
        threshold: Minimum confidence to keep.

    Returns:
        ``(detections, rejections)`` — valid detections in ``[x1, y1, x2, y2]``
        pixel coordinates, plus one reason per dropped entry.
    """
    detections: list[dict[str, Any]] = []
    rejections: list[str] = []

    for index, item in enumerate(raw or []):
        if not isinstance(item, dict):
            rejections.append(f"#{index}: entry is not an object")
            continue

        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            rejections.append(f"#{index}: bbox is not four numbers")
            continue

        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError):
            rejections.append(f"#{index}: bbox contains non-numeric values")
            continue

        if any(value != value for value in (x1, y1, x2, y2)):  # NaN check
            rejections.append(f"#{index}: bbox contains NaN")
            continue

        # Clamp to the frame, then reject degenerate boxes.
        x1 = max(0.0, min(x1, float(width)))
        x2 = max(0.0, min(x2, float(width)))
        y1 = max(0.0, min(y1, float(height)))
        y2 = max(0.0, min(y2, float(height)))
        if x2 <= x1 or y2 <= y1:
            rejections.append(f"#{index}: bbox has no area after clamping")
            continue

        try:
            score = float(item.get("confidence"))
        except (TypeError, ValueError):
            rejections.append(f"#{index}: confidence is not numeric")
            continue
        if score < threshold:
            rejections.append(f"#{index}: confidence {score:.4f} < {threshold}")
            continue

        detections.append(
            {
                "label": str(item.get("label") or "lesion"),
                "class_id": item.get("class_id"),
                "confidence": round(score, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_format": "xyxy_pixels",
            }
        )

    # Most confident first: downstream stages pick the top lesion.
    detections.sort(key=lambda detection: detection["confidence"], reverse=True)
    return detections, rejections


def _is_gpu_unavailable(message: str) -> bool:
    """Whether a Modal error means the requested accelerator is not available."""
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in (
            "payment method",
            "gpu",
            "accelerator",
            "insufficient",
            "quota",
        )
    )


class EndoDetectTool(Tool):
    name = "endo_detect"
    description = (
        "Detect candidate lesions in an endoscopy image and return bounding boxes "
        "with confidence scores from an isolated Modal sandbox. Detection only — it "
        "locates regions, it does not classify them."
    )
    kind = ToolKind.READ
    schema = EndoDetectParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoDetectParams(**invocation.params)
        img_path = Path(params.image_path)
        if not img_path.is_file():
            return ToolResult.error_result(
                f"Image file not found: {params.image_path}",
                metadata={"inference_status": "invalid_input"},
            )

        script_code = _build_detect_script(params.confidence, params.weight_path)
        wall_started = time.perf_counter()

        try:
            data: dict[str, Any] = await run_in_modal_sandbox_async(
                script_code=script_code,
                image_path=img_path,
                remote_image_name="input.jpg",
                gpu=params.gpu,
                pip_packages=[
                    "torch",
                    "torchvision",
                    "numpy",
                    "pillow",
                    "ultralytics",
                ],
            )
        except Exception as exc:
            message = str(exc)
            if params.gpu and _is_gpu_unavailable(message):
                # Never silently downgrade: the caller asked for hardware and did
                # not get it, so say so and let them decide.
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
                f"EndoDetectTool failed: {message}",
                metadata={
                    "image_path": str(img_path),
                    "inference_status": "failed",
                    "error": message,
                },
            )

        status = str(data.get("inference_status") or "ok")
        width, height = data.get("image_size") or [0, 0]

        metadata: dict[str, Any] = {
            "image_path": str(img_path),
            "image_id": params.image_id or img_path.stem,
            "case_id": params.case_id,
            "model_name": data.get("model_name"),
            "model_version": data.get("model_version"),
            "inference_status": status,
            "detections": [],
            "count": 0,
            "image_size": [width, height],
            "confidence_threshold": params.confidence,
            "class_names": data.get("class_names") or {},
            "num_classes": data.get("num_classes") or 0,
            "used_checkpoint": bool(data.get("used_checkpoint")),
            "weight_path": params.weight_path,
            "device": data.get("device"),
            "inference_ms": data.get("inference_ms"),
            "total_ms": round((time.perf_counter() - wall_started) * 1000, 2),
            "rejected_detections": [],
        }

        if status != "ok":
            detail = data.get("error") or "no inference was performed"
            if status == "checkpoint_missing":
                detail = (
                    f"no checkpoint at {params.weight_path}; upload the YOLO weights "
                    "to the endo-weights volume before relying on detection"
                )
            metadata["error"] = detail
            return ToolResult.error_result(
                f"Detection unavailable ({status}): {detail}", metadata=metadata
            )

        detections, rejections = _validate_detections(
            data.get("detections"), int(width), int(height), params.confidence
        )
        metadata["detections"] = detections
        metadata["count"] = len(detections)
        metadata["rejected_detections"] = rejections

        lines = [
            f"Detections found: {len(detections)} (conf >= {params.confidence})",
            f"Model: {metadata['model_name']} (v{metadata['model_version']}), "
            f"classes={metadata['num_classes']} | Device: {metadata['device']}",
            f"Image: {width}x{height} | Inference: {metadata['inference_ms']} ms "
            f"| Total: {metadata['total_ms']} ms",
        ]
        for index, detection in enumerate(detections, start=1):
            lines.append(
                f"  {index}. {detection['label']} — conf={detection['confidence']}, "
                f"bbox={detection['bbox']}"
            )
        if rejections:
            lines.append(f"Dropped {len(rejections)} unusable box(es).")

        return ToolResult.success_result("\n".join(lines), metadata=metadata)

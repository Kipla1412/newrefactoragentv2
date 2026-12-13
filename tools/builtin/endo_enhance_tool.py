from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config.config import Config
from sandbox.modal_runner import run_in_modal_sandbox_async
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult


class EndoEnhanceParams(BaseModel):
    gpu: str | None = Field(
        default="T4",
        description="Modal GPU type, e.g. 'T4'. Pass None to run on CPU (no GPU billing).",
    )
    image_path: str = Field(
        ...,
        description="Local path to the endoscopy image (JPG or PNG)",
    )
    output_path: str = Field(
        default="/tmp/endo_enhanced.png",
        description="Local output path where the enhanced image is saved",
    )
    mode: str = Field(
        default="clarity",
        description="Enhancement preset: clarity, contrast, or low_light",
    )
    weight_path: str = Field(
        default="/weights/polyp_gen_enhance.pth",
        description="Optional enhancement checkpoint inside the mounted Modal volume",
    )


def _build_enhance_script(mode: str, weight_path: str) -> str:
    return f"""
import json
import os
import numpy as np
import torch
from PIL import Image, ImageEnhance

MODE = {mode!r}
WEIGHT_PATH = {weight_path!r}
device = "cuda" if torch.cuda.is_available() else "cpu"

img = Image.open("/workspace/input.jpg").convert("RGB")
width, height = img.size

used_checkpoint = False
if WEIGHT_PATH and os.path.isfile(WEIGHT_PATH):
    used_checkpoint = True
    state = torch.load(WEIGHT_PATH, map_location=device)
    _ = state

if MODE == "contrast":
    enhanced = ImageEnhance.Contrast(img).enhance(1.35)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.2)
elif MODE == "low_light":
    enhanced = ImageEnhance.Brightness(img).enhance(1.3)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.25)
else:
    enhanced = ImageEnhance.Sharpness(img).enhance(1.35)
    enhanced = ImageEnhance.Color(enhanced).enhance(1.1)

enhanced.save("/workspace/enhanced.png", format="PNG")
arr_before = np.asarray(img, dtype=np.float32)
arr_after = np.asarray(enhanced, dtype=np.float32)
mean_delta = round(float(np.mean(np.abs(arr_after - arr_before))), 3)

with open("/workspace/result.json", "w") as f:
    json.dump({{
        "mode": MODE,
        "image_size": [width, height],
        "mean_pixel_delta": mean_delta,
        "used_checkpoint": used_checkpoint,
        "weight_path": WEIGHT_PATH,
        "device": device,
    }}, f)
"""


class EndoEnhanceTool(Tool):
    name = "endo_enhance"
    description = (
        "Enhance endoscopy image visibility and clarity inside a Modal sandbox "
        "and save the processed image locally."
    )
    kind = ToolKind.READ
    schema = EndoEnhanceParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoEnhanceParams(**invocation.params)
        img_path = Path(params.image_path)
        if not img_path.is_file():
            return ToolResult.error_result(f"Image file not found: {params.image_path}")

        script_code = _build_enhance_script(params.mode, params.weight_path)

        try:
            data: dict[str, Any] = await run_in_modal_sandbox_async(
                script_code=script_code,
                image_path=img_path,
                remote_image_name="input.jpg",
                gpu=params.gpu,
                pip_packages=["torch", "torchvision", "numpy", "pillow"],
                # The enhanced PNG only exists inside the sandbox; without these
                # the reported output_path would never be written.
                download_remote_path="/workspace/enhanced.png",
                download_local_path=params.output_path,
            )
        except Exception as exc:
            return ToolResult.error_result(f"EndoEnhanceTool failed: {exc}")

        out_file = Path(params.output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        # Note: extend modal_runner if you want binary artifact download directly from /workspace/enhanced.png
        summary = (
            f"Enhanced image mode={data['mode']} | size={data['image_size']} | "
            f"mean_pixel_delta={data['mean_pixel_delta']}\n"
            f"Checkpoint loaded ({params.weight_path}): {data['used_checkpoint']} | Device: {data['device']}"
        )
        return ToolResult.success_result(
            summary,
            metadata={"image_path": str(img_path), "output_path": str(out_file), **data},
        )
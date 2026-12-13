from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config.config import Config
from sandbox.modal_runner import run_in_modal_sandbox_async
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult

#: Label order of the AFACNet 4-class head.
AFACNET_PATHOLOGIES = ("Adenoma", "Cancer", "Normal", "Polyp")

#: Labels that always warrant specialist review regardless of confidence.
#: Overridable per call so a differently-labelled checkpoint (e.g. Kvasir) can
#: supply its own risk vocabulary instead of silently never escalating.
DEFAULT_HIGH_RISK_LABELS: tuple[str, ...] = ("Adenoma", "Cancer")

#: Confidence below which any prediction needs a human look.
DEFAULT_REVIEW_THRESHOLD = 0.75

#: Verified label order of the Kvasir V2 ViT checkpoint
#: (``mmuratarat/kvasir-v2-classifier``). Source: that repository's ``config.json``
#: ``id2label`` map. Not every eight-class ViT uses these labels.
KVASIR_V2_LABELS: tuple[str, ...] = (
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
)

#: SHA-256 of that checkpoint's ``pytorch_model.bin``, as published by the Hub.
#: Identity is checked by hash rather than filename: a renamed or different
#: eight-class model must not inherit Kvasir labels.
KVASIR_V2_SHA256 = "2fd2526a95c9f4ae4667982d55065588aefc861114f6134e4d8954e0d82a5256"


class EndoClassifyParams(BaseModel):
    gpu: str | None = Field(
        default="T4",
        description="Modal GPU type, e.g. 'T4'. Pass None to run on CPU (no GPU billing).",
    )
    image_path: str = Field(
        ...,
        description="Local path to the endoscopy image or lesion crop (JPG or PNG)",
    )
    bbox: list[int] | None = Field(
        default=None,
        description="Optional bounding box [x1, y1, x2, y2] to crop before classification",
    )
    weight_path: str = Field(
        default="/weights/kvasir_vit_cls.bin",
        description=(
            "Checkpoint inside the mounted Modal volume at /weights. The default is the "
            "Kvasir ViT classifier; point at /weights/afacnet_cls.pth for AFACNet."
        ),
    )
    labels: list[str] | None = Field(
        default=None,
        description=(
            "Class names in head order. Use for multi-class checkpoints that do not "
            "store their labels; otherwise classes are reported as class_0..class_N."
        ),
    )
    review_threshold: float = Field(
        default=DEFAULT_REVIEW_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Confidence below which a prediction requires specialist review",
    )
    high_risk_labels: list[str] | None = Field(
        default=None,
        description=(
            "Class names that always require specialist review, whatever the "
            "confidence. Defaults to Adenoma/Cancer."
        ),
    )
    case_id: str | None = Field(
        default=None,
        description="Optional case identifier, echoed into the structured result",
    )
    image_id: str | None = Field(
        default=None,
        description="Optional image identifier. Defaults to the image file stem.",
    )


def _build_classify_script(
    bbox: list[int] | None,
    weight_path: str,
    labels: list[str] | None,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    high_risk_labels: list[str] | None = None,
) -> str:
    """Build the sandbox script.

    Two architectures are supported because both kinds of checkpoint exist in
    practice:

    * **AFACNet** — ResNet18 over a 6-channel (real + imaginary) FFT tensor, 4
      classes. The original path.
    * **ViT-B/16** — plain RGB with a ``vit.*`` prefixed state dict and an
      ``N``-class ``classifier`` head, e.g. a Kvasir fine-tune.

    The architecture is chosen from the checkpoint itself, so either file can be
    passed to ``weight_path``. The original load used ``strict=False``, which is
    dangerous: a shape mismatch loads *nothing* yet still reported success. The
    script now counts matching tensors and fails when fewer than half match — a
    partly-random classifier is worse than a clear error.
    """
    return f"""
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

AFACNET_PATHOLOGIES = {list(AFACNET_PATHOLOGIES)!r}
REQUESTED_LABELS = {labels!r}
BBOX = {bbox!r}
WEIGHT_PATH = {weight_path!r}
REVIEW_THRESHOLD = {float(review_threshold)!r}
HIGH_RISK_LABELS = {{str(label) for label in {list(high_risk_labels or DEFAULT_HIGH_RISK_LABELS)!r}}}
KVASIR_LABELS = {list(KVASIR_V2_LABELS)!r}
KVASIR_SHA256 = {KVASIR_V2_SHA256!r}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_state(path):
    # The Kvasir checkpoint is a bare state dict; AFACNet may be wrapped.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


def strip_prefix(state):
    if any(k.startswith("module.") for k in state):
        return {{k[len("module."):]: v for k, v in state.items()}}
    return state


def is_vit(state):
    return any(k.startswith("vit.") or k.startswith("encoder.layer") for k in state)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remap_hf_vit(state):
    # HuggingFace keeps query/key/value as three tensors and names layers
    # `vit.encoder.layer.N.*`; torchvision fuses them into one `in_proj_*` tensor
    # and names layers `encoder.layers.encoder_layer_N.*`. Translating here keeps
    # the sandbox free of a transformers dependency.
    out = dict()
    out["class_token"] = state["vit.embeddings.cls_token"]
    out["encoder.pos_embedding"] = state["vit.embeddings.position_embeddings"]
    out["conv_proj.weight"] = state["vit.embeddings.patch_embeddings.projection.weight"]
    out["conv_proj.bias"] = state["vit.embeddings.patch_embeddings.projection.bias"]
    out["encoder.ln.weight"] = state["vit.layernorm.weight"]
    out["encoder.ln.bias"] = state["vit.layernorm.bias"]
    out["heads.head.weight"] = state["classifier.weight"]
    out["heads.head.bias"] = state["classifier.bias"]

    layers = sorted(set(
        int(key.split(".")[3]) for key in state if key.startswith("vit.encoder.layer.")
    ))
    for index in layers:
        src = "vit.encoder.layer." + str(index) + "."
        dst = "encoder.layers.encoder_layer_" + str(index) + "."
        out[dst + "self_attention.in_proj_weight"] = torch.cat([
            state[src + "attention.attention.query.weight"],
            state[src + "attention.attention.key.weight"],
            state[src + "attention.attention.value.weight"],
        ], dim=0)
        out[dst + "self_attention.in_proj_bias"] = torch.cat([
            state[src + "attention.attention.query.bias"],
            state[src + "attention.attention.key.bias"],
            state[src + "attention.attention.value.bias"],
        ], dim=0)
        out[dst + "self_attention.out_proj.weight"] = state[src + "attention.output.dense.weight"]
        out[dst + "self_attention.out_proj.bias"] = state[src + "attention.output.dense.bias"]
        out[dst + "ln_1.weight"] = state[src + "layernorm_before.weight"]
        out[dst + "ln_1.bias"] = state[src + "layernorm_before.bias"]
        out[dst + "ln_2.weight"] = state[src + "layernorm_after.weight"]
        out[dst + "ln_2.bias"] = state[src + "layernorm_after.bias"]
        out[dst + "mlp.0.weight"] = state[src + "intermediate.dense.weight"]
        out[dst + "mlp.0.bias"] = state[src + "intermediate.dense.bias"]
        out[dst + "mlp.3.weight"] = state[src + "output.dense.weight"]
        out[dst + "mlp.3.bias"] = state[src + "output.dense.bias"]

    return out


def crop_to_bbox(image):
    if BBOX is None or len(BBOX) != 4:
        return image
    w, h = image.size
    x1, y1, x2, y2 = BBOX
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(x1 + 1, min(int(x2), w))
    y2 = max(y1 + 1, min(int(y2), h))
    return image.crop((x1, y1, x2, y2))


def swap_fft(img, crop=(40, 40), pmask=0.15):
    width, high = img.shape[1], img.shape[2]
    crop_x = [int((width / crop[0]) * i) for i in range(crop[0] + 1)]
    crop_y = [int((high / crop[1]) * i) for i in range(crop[1] + 1)]
    im_list = []
    for j in range(len(crop_y) - 1):
        for i in range(len(crop_x) - 1):
            patch = img[:, crop_y[j]:min(crop_y[j + 1], high), crop_x[i]:min(crop_x[i + 1], width)]
            freq = np.fft.fftshift(np.fft.fftn(patch))
            low_freq = freq[:, freq.shape[1]-2:freq.shape[1]+2, freq.shape[2]-2:freq.shape[2]+2].copy()
            total_idx = freq.shape[1] * freq.shape[2]
            mask_num = int(total_idx * pmask)
            for k in random.sample(range(0, total_idx), mask_num):
                freq[:, k // freq.shape[1], k % freq.shape[2]] = 0
            freq[:, freq.shape[1]-2:freq.shape[1]+2, freq.shape[2]-2:freq.shape[2]+2] = low_freq
            im_list.append(freq)
    rows = [np.concatenate(im_list[r*crop[0]:(r+1)*crop[0]], axis=1) for r in range(crop[0])]
    return np.concatenate(rows, axis=2)


pil_img = crop_to_bbox(Image.open("/workspace/input.jpg").convert("RGB"))


class IncompatibleCheckpoint(Exception):
    pass


class InvalidLabels(Exception):
    pass


payload = {{
    "inference_status": "checkpoint_missing",
    "weight_path": WEIGHT_PATH,
    "model_name": os.path.basename(WEIGHT_PATH) if WEIGHT_PATH else None,
    "architecture": None,
    "class_names": [],
    "num_classes": 0,
    "matched_keys": 0,
    "total_keys": 0,
    "used_checkpoint": False,
    "probabilities": {{}},
    "probabilities_by_index": [],
    "predicted_class_index": None,
    "predicted_label": None,
    "label_source": "unknown",
    "confidence": None,
    "requires_specialist_review": None,
    "device": str(device),
    "inference_ms": 0.0,
    "error": None,
}}

if WEIGHT_PATH and os.path.isfile(WEIGHT_PATH):
    try:
        state = strip_prefix(load_state(WEIGHT_PATH))
        payload["inference_status"] = "ok"

        if is_vit(state):
            # ---- ViT-B/16 from a HuggingFace-named checkpoint ------
            # torchvision's vit_b_16 is the same architecture; only the key names
            # differ, so they are remapped rather than adding transformers.
            from torchvision.models import vit_b_16

            head_keys = [k for k in state if k.endswith("classifier.weight")]
            if not head_keys:
                raise IncompatibleCheckpoint(
                    "checkpoint has ViT weights but no classifier head, so the class "
                    "count cannot be determined"
                )
            num_classes = int(state[head_keys[0]].shape[0])

            remapped = remap_hf_vit(state)
            state = remapped

            model = vit_b_16(weights=None)
            model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

            if REQUESTED_LABELS:
                # A caller-supplied vocabulary is an explicit override, but a wrong
                # length would silently mislabel every class, so it must match.
                if len(REQUESTED_LABELS) != num_classes:
                    raise InvalidLabels(
                        "labels has " + str(len(REQUESTED_LABELS)) + " entries but the "
                        "model outputs " + str(num_classes) + " classes"
                    )
                class_names = list(REQUESTED_LABELS)
                label_source = "provided"
            elif num_classes == len(KVASIR_LABELS) and file_sha256(WEIGHT_PATH) == KVASIR_SHA256:
                # Identity is the checkpoint hash, not the filename: only this exact
                # artifact is known to use the Kvasir V2 ordering.
                class_names = list(KVASIR_LABELS)
                label_source = "checkpoint_config"
            else:
                # Every other checkpoint keeps placeholders. An eight-class ViT is
                # not assumed to be Kvasir V2.
                class_names = ["class_" + str(i) for i in range(num_classes)]
                label_source = "placeholder"

            prepare = transforms.Compose([
                transforms.Resize([224, 224]),
                transforms.ToTensor(),
                # Verified against the checkpoint's own preprocessor_config.json
                # (mmuratarat/kvasir-v2-classifier): image_mean = image_std =
                # [0.5, 0.5, 0.5], ImageNet statistics here shift every patch
                # embedding and cost accuracy without raising any error.
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])
            tensor_in = prepare(pil_img).unsqueeze(0).to(device)
            architecture = "vit_b_16/" + str(num_classes)
        else:
            # ---- AFACNet: ResNet18 over a 6-channel FFT representation ------
            from torchvision.models import resnet18

            if REQUESTED_LABELS:
                class_names = list(REQUESTED_LABELS)
                label_source = "provided"
            else:
                # AFACNet's class order is fixed by its training code upstream
                # (pathologies = ["Adenoma", "Cancer", "Normal", "Polyp"]).
                class_names = list(AFACNET_PATHOLOGIES)
                label_source = "architecture_default"

            model = resnet18(weights=None)
            model.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model.fc = nn.Linear(model.fc.in_features, len(class_names))

            resized = transforms.Resize([400, 400])(pil_img)
            arr = np.array(resized, dtype=np.float32) / 255.0
            arr = arr.transpose((2, 0, 1))

            freq_img = swap_fft(arr, crop=(40, 40), pmask=0.15)
            f_complex = np.concatenate((np.real(freq_img), np.imag(freq_img)), axis=0)
            tensor_in = torch.tensor(f_complex, dtype=torch.float32).unsqueeze(0).to(device)
            architecture = "afacnet-resnet18/" + str(len(class_names))

        payload["architecture"] = architecture
        payload["class_names"] = class_names
        payload["num_classes"] = len(class_names)

        model = model.to(device)
        # Count against the remapped dict: the raw file has extra keys (e.g. q/k/v
        # are three tensors here but one fused tensor there), so comparing
        # post-remap counts is the only meaningful "did everything load" test.
        payload["total_keys"] = len(state)
        target = model.state_dict()
        compatible = {{
            k: v for k, v in state.items()
            if k in target and tuple(target[k].shape) == tuple(v.shape)
        }}
        payload["matched_keys"] = len(compatible)

        # Every tensor must line up. A partial load would leave part of the network
        # randomly initialised while still reporting success, which is worse than
        # an outright failure. The load below is strict on purpose.
        if len(compatible) != len(state):
            missing = sorted(set(state) - set(compatible))[:5]
            raise IncompatibleCheckpoint(
                "only " + str(len(compatible)) + "/" + str(len(state))
                + " tensors matched the " + architecture + " model for "
                + str(num_classes) + " classes; first unmatched: "
                + ", ".join(missing)
            )

        model.load_state_dict(compatible, strict=True)
        payload["used_checkpoint"] = True
        model.eval()

        inference_started = time.perf_counter()
        with torch.inference_mode():
            probs = torch.softmax(model(tensor_in), dim=1)[0].detach().cpu().numpy()
        payload["inference_ms"] = round((time.perf_counter() - inference_started) * 1000, 2)

        scores = {{label: round(float(prob), 4) for label, prob in zip(class_names, probs)}}
        top_index = int(max(range(len(probs)), key=lambda i: float(probs[i])))
        top_label = class_names[top_index]
        top_conf = float(scores[top_label])

        payload["probabilities"] = scores
        # Index-preserving view: keeps traceability even when labels are supplied
        # by a caller, so a wrong label list can always be audited against indices.
        payload["probabilities_by_index"] = [
            {{"index": i, "label": class_names[i], "probability": round(float(prob), 4)}}
            for i, prob in enumerate(probs)
        ]
        payload["predicted_class_index"] = top_index
        payload["predicted_label"] = top_label
        payload["label_source"] = label_source
        payload["confidence"] = top_conf
        payload["requires_specialist_review"] = (
            top_conf < REVIEW_THRESHOLD or top_label in HIGH_RISK_LABELS
        )
        payload["high_risk_labels"] = sorted(HIGH_RISK_LABELS)
        payload["review_threshold"] = REVIEW_THRESHOLD
    except InvalidLabels as exc:
        payload["inference_status"] = "invalid_labels"
        payload["used_checkpoint"] = False
        payload["error"] = str(exc)
    except IncompatibleCheckpoint as exc:
        payload["inference_status"] = "incompatible_checkpoint"
        payload["used_checkpoint"] = False
        payload["error"] = str(exc)
    except Exception as exc:
        payload["inference_status"] = "failed"
        payload["used_checkpoint"] = False
        payload["error"] = str(exc)

with open("/workspace/result.json", "w") as f:
    json.dump(payload, f)
"""


def _is_gpu_unavailable(message: str) -> bool:
    """Whether a Modal error means the requested accelerator is not available."""
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in ("payment method", "gpu", "accelerator", "insufficient", "quota")
    )


class EndoClassifyTool(Tool):
    name = "endo_classify"
    description = (
        "Classify an endoscopy image or lesion crop inside an isolated Modal sandbox. "
        "Handles AFACNet (ResNet18 over a 6-channel FFT input, 4 classes) and "
        "ViT-B/16 checkpoints, choosing the architecture from the checkpoint itself."
    )
    kind = ToolKind.READ
    schema = EndoClassifyParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoClassifyParams(**invocation.params)
        img_path = Path(params.image_path)
        if not img_path.is_file():
            return ToolResult.error_result(
                f"Image file not found: {params.image_path}",
                metadata={"inference_status": "invalid_input"},
            )

        script_code = _build_classify_script(
            params.bbox,
            params.weight_path,
            params.labels,
            review_threshold=params.review_threshold,
            high_risk_labels=params.high_risk_labels,
        )
        wall_started = time.perf_counter()

        try:
            data: dict[str, Any] = await run_in_modal_sandbox_async(
                script_code=script_code,
                image_path=img_path,
                remote_image_name="input.jpg",
                gpu=params.gpu,
                pip_packages=["torch", "torchvision", "numpy", "pillow"],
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
                f"EndoClassifyTool failed: {message}",
                metadata={
                    "image_path": str(img_path),
                    "inference_status": "failed",
                    "error": message,
                },
            )

        status = str(data.get("inference_status") or "ok")
        metadata: dict[str, Any] = {
            "image_path": str(img_path),
            "image_id": params.image_id or img_path.stem,
            "case_id": params.case_id,
            "bbox": params.bbox,
            "model_name": data.get("model_name"),
            "architecture": data.get("architecture"),
            "inference_status": status,
            "probabilities": data.get("probabilities") or {},
            "probabilities_by_index": data.get("probabilities_by_index") or [],
            "predicted_class_index": data.get("predicted_class_index"),
            "predicted_label": data.get("predicted_label"),
            "label_source": data.get("label_source") or "unknown",
            "confidence": data.get("confidence"),
            "requires_specialist_review": data.get("requires_specialist_review"),
            "class_names": data.get("class_names") or [],
            "num_classes": data.get("num_classes") or 0,
            "matched_keys": data.get("matched_keys") or 0,
            "total_keys": data.get("total_keys") or 0,
            "used_checkpoint": bool(data.get("used_checkpoint")),
            "weight_path": params.weight_path,
            "device": data.get("device"),
            "inference_ms": data.get("inference_ms"),
            "total_ms": round((time.perf_counter() - wall_started) * 1000, 2),
            "review_threshold": data.get("review_threshold", params.review_threshold),
            "high_risk_labels": data.get("high_risk_labels") or [],
        }

        if status != "ok":
            detail = data.get("error") or "no inference was performed"
            if status == "checkpoint_missing":
                detail = (
                    f"no checkpoint at {params.weight_path}; a prediction from an "
                    "unloaded network would be meaningless"
                )
            metadata["error"] = detail
            return ToolResult.error_result(
                f"Classification unavailable ({status}): {detail}", metadata=metadata
            )

        rendered = ", ".join(
            f"{name}={value}" for name, value in metadata["probabilities"].items()
        )
        summary = (
            f"Predicted: {metadata['predicted_label']} "
            f"[index {metadata['predicted_class_index']}] "
            f"(confidence: {metadata['confidence']})\n"
            f"Probabilities: {rendered}\n"
            f"Specialist review required: {metadata['requires_specialist_review']}\n"
            f"Model: {metadata['model_name']} ({metadata['architecture']}) | "
            f"tensors {metadata['matched_keys']}/{metadata['total_keys']} | "
            f"Device: {metadata['device']} | Inference: {metadata['inference_ms']} ms"
        )
        if metadata["label_source"] == "placeholder":
            summary += (
                f"\nLabels: placeholders (class_0..class_{metadata['num_classes'] - 1}). "
                "The checkpoint stores no class names; pass `labels` in head order to "
                "get semantic names."
            )
        return ToolResult.success_result(summary, metadata=metadata)

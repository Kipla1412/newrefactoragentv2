"""Endoscopy VQA — evidence-grounded vision answers.

This replaces a tool that previously computed image statistics and returned a
templated sentence. It now asks a vision model, but only after the privacy gate in
``config.config.EndoscopyVQASection`` explicitly permits sending patient imagery
off-process. When blocked it refuses; it never fabricates an answer and never
substitutes another model.

The answer is required to separate three things: what is directly visible, what a
model predicted (with numbers and a source), and what the inputs cannot support.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from config.config import Config, EndoscopyVQASection
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult

#: Longest edge sent to the provider. Keeps payloads small; the mask/overlay are
#: 256 px and source frames are usually <= 1024 px.
MAX_IMAGE_EDGE = 768

#: Evidence text is bounded so a large bundle cannot crowd out the question.
MAX_EVIDENCE_CHARS = 2400

SYSTEM_PROMPT = (
    "You are an endoscopic image analysis assistant. You answer a clinician's "
    "question using ONLY the supplied image(s) and tool evidence.\n\n"
    "Rules:\n"
    "1. 'observations' may describe only what is visible in the image.\n"
    "2. Every quantitative claim must appear in 'model_evidence' and name its "
    "source tool (endo_detect, endo_classify, endo_segment) with the number.\n"
    "3. List in 'missing' every stage whose status is not ok. Never describe "
    "evidence that is marked missing.\n"
    "4. 'uncertainty' must state what cannot be concluded from these inputs.\n"
    "5. Never give a diagnosis, stage a disease, or name a malignancy. You may "
    "describe findings and recommend specialist review.\n"
    "6. Do not invent findings not supported by the image or evidence.\n\n"
    "Reply with JSON only, using these keys: observations (list of strings), "
    "model_evidence (list of {source, statement}), missing (list of strings), "
    "uncertainty (list of strings), evidence_refs (list of strings), answer (string)."
)


class EndoVQAParams(BaseModel):
    gpu: str | None = Field(
        default=None,
        description="Accepted for tool uniformity; VQA runs outside the sandbox.",
    )
    image_path: str = Field(..., description="Local path to the endoscopy image")
    question: str = Field(..., description="The clinician's question")
    evidence: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Tool results from detection, classification and segmentation. Each entry "
            "should carry at least 'inference_status'."
        ),
    )
    include_overlay: bool = Field(
        True, description="Attach the segmentation overlay when available"
    )
    model: str | None = Field(None, description="Override the configured vision model")
    case_id: str | None = Field(default=None)
    image_id: str | None = Field(default=None)


def _encode_image(path: str | Path) -> str | None:
    """JPEG data URL, downscaled. Returns None when the file cannot be read."""
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


#: Provider-facing allow-list. Anything not named here (weight paths, device,
#: inference implementation details, internal ids, latency) stays local.
_SAFE_FIELDS = {
    "detection": ("inference_status", "count", "detections"),
    "classification": (
        "inference_status", "predicted_label", "predicted_class_index",
        "confidence", "probabilities", "label_source", "requires_specialist_review",
    ),
    "segmentation": (
        "inference_status", "mask_pixels", "coverage_percent", "mask_bbox", "num_regions",
    ),
    "vqa": (),
}

_SAFE_DETECTION_FIELDS = ("label", "class_id", "confidence", "bbox")


def _sanitize_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Strip everything an external vision provider does not need.

    Removes ``weight_path``, checkpoint paths, device, latency and any other
    provenance or internal field, so enabling the gate cannot leak local paths or
    implementation detail.
    """
    safe: dict[str, Any] = {}
    for stage, allowed in _SAFE_FIELDS.items():
        stage_data = (evidence or {}).get(stage)
        if not isinstance(stage_data, dict):
            continue
        entry: dict[str, Any] = {}
        for key in allowed:
            if key not in stage_data:
                continue
            if key == "detections" and isinstance(stage_data[key], list):
                entry[key] = [
                    {k: d.get(k) for k in _SAFE_DETECTION_FIELDS if k in d}
                    for d in stage_data[key]
                    if isinstance(d, dict)
                ]
            else:
                entry[key] = stage_data[key]
        if entry:
            safe[stage] = entry
    return safe


def _evidence_text(evidence: dict[str, Any]) -> str:
    """Structured, bounded rendering of sanitized tool results."""
    try:
        rendered = json.dumps(_sanitize_evidence(evidence), indent=1, default=str)
    except Exception:
        rendered = "{}"
    return rendered[:MAX_EVIDENCE_CHARS]


def resolve_vision_model(config: Config, override: str | None = None) -> str:
    """Resolve a configured vision model to a LiteLLM-routable identifier.

    ``VISION_MODEL_NAME`` and ``endoscopy.vqa.model`` hold *logical* names (this
    repository sets ``vision``), which LiteLLM cannot route. Resolve them through
    the framework's model definitions, whose ``to_litellm_model()`` yields
    ``<provider>/<name>``.

    Args:
        config: Runtime configuration.
        override: Explicit model from the tool call, taking precedence.

    Returns:
        A provider-qualified LiteLLM model string.

    Raises:
        ValueError: when a configured name cannot be resolved to a provider id.
    """
    section = getattr(getattr(config, "endoscopy", None), "vqa", None)
    configured = override or getattr(section, "model", None) or os.environ.get("VISION_MODEL_NAME")
    if not configured:
        return "openai/gpt-4o-mini"

    definitions = getattr(getattr(config, "models", None), "definitions", None) or {}
    if configured in definitions:
        return definitions[configured].to_litellm_model()

    if "/" in configured:
        return configured

    default_model = getattr(config, "model", None)
    if default_model is not None and getattr(default_model, "name", None) == configured:
        return default_model.to_litellm_model()

    raise ValueError(
        f"Vision model '{configured}' is neither a provider-qualified LiteLLM id nor a "
        f"name defined in models: (available: {sorted(definitions) or 'none'}). Set "
        f"endoscopy.vqa.model or VISION_MODEL_NAME to e.g. 'openai/gpt-4o-mini'."
    )


def _parse_answer(text: str) -> dict[str, Any] | None:
    """Parse the model's JSON, tolerating a fenced block or surrounding prose."""
    candidate = (text or "").strip()
    if not candidate:
        return None
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_completion(event: Any) -> bool:
    """Whether a client stream event carries the final text."""
    name = getattr(getattr(event, "type", None), "name", None) or str(
        getattr(event, "type", "")
    )
    return "MESSAGE_COMPLETE" in name.upper()


class EndoVQATool(Tool):
    name = "endo_vqa"
    description = (
        "Answer a clinician's question about an endoscopy image using a vision "
        "model plus detection, classification and segmentation evidence. Refuses "
        "when external vision calls are not explicitly permitted."
    )
    kind = ToolKind.READ
    schema = EndoVQAParams

    def __init__(self, config: Config, client: Any | None = None) -> None:
        super().__init__(config)
        self._client = client

    def _vqa_section(self) -> EndoscopyVQASection:
        endoscopy = getattr(self.config, "endoscopy", None)
        return getattr(endoscopy, "vqa", None) or EndoscopyVQASection()

    def _framework_credentials(self) -> dict[str, Any]:
        """Framework ``API_KEY``/``BASE_URL``, forwarded to LiteLLM.

        The deployment authenticates with ``API_KEY``; a provider-native key is not
        required and may be a different account. Passing these per request keeps
        VQA on the same credential as the rest of the framework.
        """
        key = getattr(self.config, "api_key", None) or os.environ.get("API_KEY")
        credentials: dict[str, Any] = {}
        if key:
            credentials["api_key"] = key
        base = os.environ.get("BASE_URL")
        if base:
            if not base.startswith(("http://", "https://")):
                base = "https://" + base
            credentials["api_base"] = base
        return credentials

    def _get_client(self) -> Any:
        if self._client is None:
            from client.llm_client import LLMClient

            self._client = LLMClient(self.config)
        return self._client

    async def _complete(
        self,
        client: Any,
        messages: list[dict],
        model: str,
        timeout: float,
        credentials: dict[str, Any] | None = None,
    ) -> str:
        """Collect text from the client's stream. Raises on error events.

        ``use_fallbacks=False`` is deliberate: a vision request that fails must
        not be re-routed to a different provider, which would disclose patient
        imagery to a vendor the operator did not choose.
        """
        chunks: list[str] = []
        async for event in client.chat_completion(
            messages,
            model=model,
            stream=False,
            use_fallbacks=False,
            **(credentials or {}),
        ):
            name = getattr(getattr(event, "type", None), "name", None) or str(
                getattr(event, "type", "")
            )
            if "ERROR" in name.upper():
                raise RuntimeError(f"vision provider error: {getattr(event, 'error', event)}")
            if _is_completion(event):
                delta = getattr(event, "text_delta", None)
                content = getattr(delta, "content", None)
                if content:
                    chunks.append(content)
        return "".join(chunks).strip()

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoVQAParams(**invocation.params)
        vqa = self._vqa_section()

        # Gate first: no client, no image read, no request while blocked.
        try:
            vqa.ensure_external_calls_allowed()
        except PermissionError as exc:
            return ToolResult.error_result(
                f"Endoscopy VQA blocked: {exc}",
                metadata={
                    "vqa_status": "blocked",
                    "external_calls_allowed": False,
                    "answer": None,
                },
            )

        img_path = Path(params.image_path)
        if not img_path.is_file():
            return ToolResult.error_result(
                f"Image file not found: {params.image_path}",
                metadata={"vqa_status": "invalid_input"},
            )

        try:
            model = resolve_vision_model(self.config, params.model)
        except ValueError as exc:
            return ToolResult.error_result(
                f"Endoscopy VQA configuration error: {exc}",
                metadata={"vqa_status": "config_error", "answer": None},
            )
        contents: list[dict[str, Any]] = [
            {"type": "text", "text": f"Clinician's question: {params.question}"},
            {
                "type": "text",
                "text": "Tool evidence (JSON; 'inference_status' != ok means the "
                "stage did not run):\n" + _evidence_text(params.evidence),
            },
        ]

        images_sent: list[str] = []
        original = _encode_image(img_path)
        if original and len(images_sent) < vqa.max_images:
            contents.append({"type": "image_url", "image_url": {"url": original}})
            images_sent.append("original")

        overlay = (params.evidence.get("segmentation") or {}).get("overlay_path")
        if (
            params.include_overlay
            and overlay
            and len(images_sent) < vqa.max_images
            and Path(overlay).is_file()
        ):
            encoded = _encode_image(overlay)
            if encoded:
                contents.append({"type": "image_url", "image_url": {"url": encoded}})
                images_sent.append("segmentation_overlay")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": contents},
        ]

        started = time.perf_counter()
        try:
            text = await self._complete(
                self._get_client(),
                messages,
                model,
                vqa.timeout,
                self._framework_credentials(),
            )
        except Exception as exc:
            return ToolResult.error_result(
                f"Endoscopy VQA failed: {exc}",
                metadata={
                    "vqa_status": "failed",
                    "model": model,
                    "images_sent": images_sent,
                    "error": str(exc),
                },
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

        parsed = _parse_answer(text)
        metadata: dict[str, Any] = {
            "vqa_status": "ok" if parsed else "unparsed_response",
            "model": model,
            "images_sent": images_sent,
            "latency_ms": elapsed_ms,
            "external_calls_allowed": True,
            "answer": (parsed or {}).get("answer") if parsed else None,
            "observations": (parsed or {}).get("observations") or [],
            "model_evidence": (parsed or {}).get("model_evidence") or [],
            "missing": (parsed or {}).get("missing") or [],
            "uncertainty": (parsed or {}).get("uncertainty") or [],
            "evidence_refs": (parsed or {}).get("evidence_refs") or [],
            "raw_response": None if parsed else text,
            "model_name": model,
            "case_id": params.case_id,
            "image_id": params.image_id or img_path.stem,
        }

        if not parsed:
            return ToolResult.error_result(
                "VQA returned a response that could not be parsed as structured JSON",
                metadata=metadata,
            )

        lines = [
            f"Answer: {metadata['answer']}",
            f"Model: {model} | images: {', '.join(images_sent) or 'none'} | {elapsed_ms} ms",
        ]
        if metadata["observations"]:
            lines.append("Observations: " + "; ".join(metadata["observations"]))
        if metadata["model_evidence"]:
            lines.append(
                "Model evidence: "
                + "; ".join(
                    f"{item.get('source')}: {item.get('statement')}"
                    for item in metadata["model_evidence"]
                )
            )
        if metadata["missing"]:
            lines.append("Not available: " + "; ".join(metadata["missing"]))
        if metadata["uncertainty"]:
            lines.append("Uncertainty: " + "; ".join(metadata["uncertainty"]))
        return ToolResult.success_result("\n".join(lines), metadata=metadata)

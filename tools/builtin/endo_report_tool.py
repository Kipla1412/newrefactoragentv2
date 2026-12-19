from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from config.config import Config
from sandbox.modal_runner import run_in_modal_sandbox_async
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult


class EndoReportParams(BaseModel):
    gpu: str | None = Field(
        default="T4",
        description="Modal GPU type, e.g. 'T4'. Pass None to run on CPU (no GPU billing).",
    )
    case_id: str = Field(
        default="END-001",
        description="Identifier for the endoscopy frame or study",
    )
    classification: dict[str, Any] = Field(
        default_factory=dict,
        description="Output metadata or summary from EndoClassifyTool",
    )
    detections: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Detected lesion items from EndoDetectTool",
    )
    segmentation: dict[str, Any] = Field(
        default_factory=dict,
        description="Segmentation summary from EndoSegmentTool",
    )
    contradictions: list[Any] = Field(
        default_factory=list,
        description="Precomputed contradictions from the workflow. Never re-detected here.",
    )
    degraded: bool = Field(
        False,
        description="Any required stage failed or was unavailable.",
    )
    detection_status: dict[str, Any] = Field(
        default_factory=dict,
        description="Outcome of the detection stage; used to say 'Not assessed'.",
    )
    classification_status: dict[str, Any] = Field(
        default_factory=dict,
        description="Outcome of the classification stage; used to say 'Not assessed'.",
    )
    segmentation_status: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Outcome of the segmentation stage, e.g. {'status': 'checkpoint_missing'}. "
            "Used to say 'Not assessed' instead of implying zero coverage."
        ),
    )
    vqa_notes: list[str] = Field(
        default_factory=list,
        description="Visual question answering notes from EndoVQATool",
    )


def _segmentation_line(
    segmentation: dict[str, Any] | None,
    segmentation_status: dict[str, Any] | None,
) -> str:
    """One report line describing segmentation.

    A missing mask is **not** zero coverage. Only a stage that actually ran may
    state a percentage; everything else says "Not assessed" with the reason, so a
    reader cannot mistake absence of evidence for evidence of absence.
    """
    info = segmentation or {}
    status = segmentation_status or {}
    state = status.get("status") or info.get("inference_status") or "not_performed"

    produced = info.get("mask_produced") is True or state == "ok"
    if not produced:
        return f"- **Segmentation:** Not assessed (`{state}`)"

    coverage = info.get("coverage_percent", 0.0)
    pixels = info.get("mask_pixels", 0)
    regions = info.get("num_regions")
    region_note = f", {regions} region(s)" if regions is not None else ""
    return f"- **Segmentation Coverage:** {coverage}% ({pixels} px{region_note})"


_CONTRADICTION_TITLES = {
    "contradiction": "Contradiction",
    "incomplete_assessment": "Incomplete assessment",
    "requires_review": "Requires review",
}


def _contradictions_section(contradictions: Any) -> list[str]:
    """Render precomputed contradictions. Tolerates malformed entries."""
    items = contradictions if isinstance(contradictions, list) else []
    lines = ["## Evidence Conflicts"]
    if not items:
        lines.append(
            "No contradictions detected by the configured rules. This is not a "
            "statement that the image is clinically normal."
        )
        return lines

    for item in items:
        if isinstance(item, dict):
            kind, detail, stages = item.get("kind"), item.get("detail"), item.get("stages")
        else:
            kind = getattr(item, "kind", None)
            detail = getattr(item, "detail", None)
            stages = getattr(item, "stages", None)
        kind = str(kind) if kind else "unknown"
        title = _CONTRADICTION_TITLES.get(kind, kind)
        detail = str(detail) if detail else "no explanation recorded"
        if isinstance(stages, (list, tuple)) and stages:
            stages_text = ", ".join(str(s) for s in stages)
        else:
            stages_text = "unspecified"
        lines.append(f"- **{title}** — {detail} (stages: {stages_text})")
    return lines


def _detection_line(
    detections: list[dict[str, Any]] | None,
    detection_status: dict[str, Any] | None,
) -> str:
    """Detection line. An empty list means 'no lesions' only if detection ran."""
    info = detection_status or {}
    state = info.get("status") or info.get("inference_status")
    dets = detections or []
    if state is None:
        state = "ok" if dets else "not_performed"
    if state != "ok":
        return f"- **Detection:** Not assessed (`{state}`)"
    return f"- **Candidate Detections:** {len(dets)}"


def _classification_line(
    classification: dict[str, Any] | None,
    classification_status: dict[str, Any] | None,
) -> str:
    """Classification line: 'Not assessed' unless the stage actually ran."""
    info = classification or {}
    status = classification_status or {}
    state = status.get("status") or info.get("inference_status") or "not_performed"
    if state != "ok":
        return f"- **Classification:** Not assessed (`{state}`)"
    label = info.get("predicted_label")
    confidence = info.get("confidence")
    if confidence is None:
        return f"- **Classification:** {label if label is not None else 'unknown'}"
    return f"- **Classification:** {label} (confidence={confidence})"


def _build_report_script(payload: dict[str, Any]) -> str:
    encoded_payload = json.dumps(payload)
    segmentation_line = _segmentation_line(
        payload.get("segmentation"), payload.get("segmentation_status")
    )
    classification_line = _classification_line(
        payload.get("classification"), payload.get("classification_status")
    )
    detection_line = _detection_line(
        payload.get("detections"), payload.get("detection_status")
    )
    contradiction_lines = _contradictions_section(payload.get("contradictions"))
    return f"""
import json

DATA = json.loads({encoded_payload!r})
SEGMENTATION_LINE = {segmentation_line!r}
CLASSIFICATION_LINE = {classification_line!r}
DETECTION_LINE = {detection_line!r}
CONTRADICTION_LINES = {contradiction_lines!r}
DEGRADED = {bool(payload.get('degraded'))!r}

cls_info = DATA.get("classification") or {{}}
dets = DATA.get("detections") or []
seg_info = DATA.get("segmentation") or {{}}
vqa_notes = DATA.get("vqa_notes") or []

pred_label = cls_info.get("predicted_label", "Unknown")
confidence = cls_info.get("confidence", 0.0)
specialist_flag = bool(
    cls_info.get("requires_specialist_review", False)
    or pred_label in {{"Adenoma", "Cancer"}}
    or len(dets) > 0
)

priority = "HIGH" if pred_label in {{"Adenoma", "Cancer"}} else ("MEDIUM" if len(dets) > 0 or specialist_flag else "ROUTINE")
specialist_text = "Yes" if specialist_flag else "No"
# A degraded case has no trustworthy singlular conclusion: never print a
# reassuring "No" or "ROUTINE" when a required stage did not run.
if DEGRADED:
    priority = "Not assessed (degraded)"
    specialist_text = "Not assessed"

lines = [
    f"# Endoscopy Triage Summary — {{DATA.get('case_id', 'END-001')}}",
    f"- **Triage Priority:** {{priority}}",
    f"- **Specialist Review Required:** {{specialist_text}}",
    CLASSIFICATION_LINE,
    DETECTION_LINE,
    SEGMENTATION_LINE,
]
lines.extend(CONTRADICTION_LINES)

if dets:
    lines.append("## Detected Regions")
    for i, item in enumerate(dets, start=1):
        lines.append(
            f"{{i}}. {{item.get('label', 'lesion')}} — conf={{item.get('confidence', 'n/a')}}, bbox={{item.get('bbox', [])}}"
        )

if vqa_notes:
    lines.append("## VQA Notes")
    for note in vqa_notes:
        lines.append(f"- {{note}}")

report_md = "\\n".join(lines)

with open("/workspace/result.json", "w") as f:
    json.dump({{
        "case_id": DATA.get("case_id", "END-001"),
        "priority": priority,
        "requires_specialist_review": specialist_flag,
        "report_markdown": report_md,
    }}, f)
"""


class EndoReportTool(Tool):
    name = "endo_report"
    description = (
        "Synthesize classification, detection, segmentation, and VQA findings into "
        "a structured endoscopy triage report inside a Modal sandbox."
    )
    kind = ToolKind.READ
    schema = EndoReportParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = EndoReportParams(**invocation.params)
        payload = {
            "case_id": params.case_id,
            "classification": params.classification,
            "detections": params.detections,
            "segmentation": params.segmentation,
            "segmentation_status": params.segmentation_status,
            "classification_status": params.classification_status,
            "detection_status": params.detection_status,
            "contradictions": params.contradictions,
            "degraded": params.degraded,
            "vqa_notes": params.vqa_notes,
        }
        script_code = _build_report_script(payload)

        try:
            data: dict[str, Any] = await run_in_modal_sandbox_async(
                script_code=script_code,
                image_path=None,
                gpu=params.gpu,
                pip_packages=["numpy"],
            )
        except Exception as exc:
            return ToolResult.error_result(f"EndoReportTool failed: {exc}")

        return ToolResult.success_result(
            data["report_markdown"],
            metadata=data,
        )
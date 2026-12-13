"""Endoscopy triage workflow.

Runs the endoscopy pipeline outside the agent loop: detect → classify → (segment /
VQA when there is a lesion or a bbox) → report. Each step is an existing builtin
tool invoked directly, so this orchestrates and does not re-implement any
inference.

Why direct invocation rather than the tool registry: every endo tool is
``ToolKind.READ`` but reaches Modal over the network, and the registry's approval
flow would pause the pipeline for confirmation between every stage. The registry
still owns discovery — these tools are registered in
``tools/builtin/__init__.py`` so an agent can call them individually.

Failure policy: detection and classification are required; segmentation, VQA and
enhancement are best-effort, because a report is still useful without them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.config import Config
from tools.base import ToolInvocation, ToolResult
from tools.builtin.endo_classify_tool import EndoClassifyTool
from tools.builtin.endo_detect_tool import EndoDetectTool
from tools.builtin.endo_enhance_tool import EndoEnhanceTool
from tools.builtin.endo_report_tool import EndoReportTool
from tools.builtin.endo_segment_tool import EndoSegmentTool
from tools.builtin.endo_vqa_tool import EndoVQATool
from utils.logging_config import get_logger

logger = get_logger(__name__)

#: Labels that always route to a specialist, regardless of confidence.
HIGH_PRIORITY_LABELS = frozenset({"Adenoma", "Cancer"})


async def _call(tool: Any, cwd: Path, **params: Any) -> ToolResult:
    """Invoke a builtin tool with the framework's own invocation type."""
    return await tool.execute(ToolInvocation(params=params, cwd=cwd))


async def run_endo_triage(
    image_path: str | Path,
    case_id: str = "END-001",
    gpu: str | None = "T4",
    *,
    config: Config | None = None,
    question: str = (
        "Describe any visible lesion, its colour and surface appearance."
    ),
    enhance: bool = False,
) -> dict[str, Any]:
    """Run the endoscopy triage pipeline and return the consolidated result.

    Args:
        image_path: Endoscopic frame to analyse.
        case_id: Case identifier recorded in the report.
        gpu: ``"T4"`` for a GPU sandbox, ``None`` for CPU. Every tool honours this;
            None avoids GPU billing.
        config: Runtime configuration. A default is built when omitted.
        question: Question posed to the visual-question-answering step.
        enhance: Also produce an enhanced image (clarity mode). Off by default
            because it costs an extra sandbox.

    Returns:
        A dict with ``case_id``, ``priority``, ``requires_specialist_review``,
        ``report_markdown`` and the per-stage payloads.

    Raises:
        FileNotFoundError: If the image does not exist.
        RuntimeError: If detection or classification fails — the report would be
            meaningless without them.
    """
    config = config or Config()
    cwd = Path(config.cwd)
    image = Path(image_path)

    if not image.is_file():
        raise FileNotFoundError(f"Endoscopy image not found: {image}")

    payload: dict[str, Any] = {"case_id": case_id}

    # 1. Detection is the entry point: it says whether there is anything to look at.
    detection = await _call(
        EndoDetectTool(config), cwd, image_path=str(image), gpu=gpu
    )
    if not detection.success:
        raise RuntimeError(f"Detection failed: {detection.error}")
    payload["detections"] = detection.metadata

    detections = detection.metadata.get("detections") or []

    # 2. Classification of the whole frame. A bbox is taken from the most
    #    confident detection when one exists, so the classifier looks at the lesion
    #    rather than the background.
    bbox = _best_bbox(detections)
    classification = await _call(
        EndoClassifyTool(config), cwd, image_path=str(image), bbox=bbox, gpu=gpu
    )
    if not classification.success:
        raise RuntimeError(f"Classification failed: {classification.error}")
    payload["classification"] = classification.metadata

    label = classification.metadata.get("predicted_label")
    needs_review = bool(classification.metadata.get("requires_specialist_review"))

    # 3. Segmentation and VQA only make sense where something was found.
    vqa_notes: list[str] = []
    if detections or bbox:
        segmentation = await _call(
            EndoSegmentTool(config), cwd, image_path=str(image), bbox=bbox, gpu=gpu
        )
        if segmentation.success:
            payload["segmentation"] = segmentation.metadata
            payload["segmentation_status"] = {"status": "ok"}
        else:
            status = (segmentation.metadata or {}).get("inference_status", "failed")
            # Recorded separately from payload["segmentation"] so a missing mask is
            # never mistaken for "0% coverage, no lesion".
            payload["segmentation_status"] = {
                "status": status,
                "error": segmentation.error,
            }
            logger.warning("Segmentation unavailable (%s): %s", status, segmentation.error)
            vqa_notes.append(f"Segmentation unavailable ({status}): {segmentation.error}")

        vqa = await _call(
            EndoVQATool(config),
            cwd,
            image_path=str(image),
            question=question,
            bbox=bbox,
            gpu=gpu,
        )
        if vqa.success:
            payload["vqa"] = vqa.metadata
            vqa_notes.extend(vqa.metadata.get("notes") or [])
        else:
            logger.warning("VQA skipped: %s", vqa.error)
            vqa_notes.append(f"Visual question answering unavailable: {vqa.error}")
    else:
        vqa_notes.append("No lesion detected; segmentation and VQA were skipped.")

    # 4. Optional enhancement, best-effort.
    if enhance:
        enhanced = await _call(EndoEnhanceTool(config), cwd, image_path=str(image), gpu=gpu)
        if enhanced.success:
            payload["enhance"] = enhanced.metadata
        else:
            logger.warning("Enhancement skipped: %s", enhanced.error)

    # 5. The report is the deliverable.
    report = await _call(
        EndoReportTool(config),
        cwd,
        case_id=case_id,
        classification=classification.metadata,
        detections=detections,
        segmentation=payload.get("segmentation") or {},
        segmentation_status=payload.get("segmentation_status") or {},
        vqa_notes=vqa_notes,
        gpu=gpu,
    )
    if not report.success:
        raise RuntimeError(f"Report generation failed: {report.error}")

    payload["report"] = report.metadata
    payload["priority"] = report.metadata.get("priority")
    payload["requires_specialist_review"] = report.metadata.get(
        "requires_specialist_review", needs_review or label in HIGH_PRIORITY_LABELS
    )
    payload["report_markdown"] = report.metadata.get("report_markdown", "")
    return payload


def _best_bbox(detections: list[dict[str, Any]]) -> list[int] | None:
    """The bbox of the most confident detection, if any."""
    boxes = [
        detection
        for detection in detections or []
        if isinstance(detection, dict) and detection.get("bbox")
    ]
    if not boxes:
        return None

    best = max(boxes, key=lambda detection: detection.get("confidence") or 0)
    bbox = best.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [int(value) for value in bbox]
    return None

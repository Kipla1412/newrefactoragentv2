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

from dataclasses import asdict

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
from customagents.endoscopy.evidence import (
    EvidenceBuilder,
    detect_contradictions,
    render_summary,
)
from utils.logging_config import get_logger

logger = get_logger(__name__)

#: Labels that always route to a specialist, regardless of confidence.
HIGH_PRIORITY_LABELS = frozenset({"Adenoma", "Cancer"})


def _is_degraded(bundle: Any, report_ok: bool) -> bool:
    """Whether any required stage failed or was unavailable.

    Skipped optional stages (segmentation/VQA not attempted) are not degradation.
    """
    stages = bundle.stages
    for name in ("detection", "classification"):
        stage = stages.get(name)
        if stage is None or stage.status != "ok":
            return True
    segmentation = stages.get("segmentation")
    if segmentation is not None and segmentation.status not in {"ok", "skipped"}:
        return True
    return not report_ok


async def _call(tool: Any, cwd: Path, **params: Any) -> ToolResult:
    """Invoke a builtin tool, converting an unexpected raise into an error result.

    Tools normally return ``error_result``; an exception must not skip the caller's
    best-effort handling and abort the whole case.
    """
    try:
        return await tool.execute(ToolInvocation(params=params, cwd=cwd))
    except Exception as exc:  # noqa: BLE001 - reported to the caller as a failure
        return ToolResult.error_result(
            f"{type(tool).__name__} raised: {exc}",
            metadata={"inference_status": "failed", "error": str(exc)},
        )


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

    # The image stem is the identifier the tools derive by convention.
    payload: dict[str, Any] = {"case_id": case_id, "image_id": image.stem}

    # 1. Detection. A failure is recorded, not fatal: classification, segmentation
    #    and VQA can still run without it.
    detection = await _call(
        EndoDetectTool(config), cwd, image_path=str(image), gpu=gpu
    )
    payload["detection"] = detection.metadata or {}
    if detection.success:
        payload["detections"] = detection.metadata
        payload["detection_status"] = {"status": "ok"}
        detections = detection.metadata.get("detections") or []
    else:
        payload["detections"] = {}
        detections = []
        payload["detection_status"] = {
            "status": (detection.metadata or {}).get("inference_status", "failed"),
            "error": detection.error,
        }
        logger.warning("Detection unavailable: %s", detection.error)

    # 2. Classification. Independent apart from the optional crop, which simply
    #    falls back to the whole frame when detection produced no box.
    bbox = _best_bbox(detections)
    classification = await _call(
        EndoClassifyTool(config), cwd, image_path=str(image), bbox=bbox, gpu=gpu
    )
    payload["classification"] = classification.metadata or {}
    if classification.success:
        label = classification.metadata.get("predicted_label")
        needs_review = bool(classification.metadata.get("requires_specialist_review"))
    else:
        label = None
        needs_review = True
        payload["classification_status"] = {
            "status": (classification.metadata or {}).get("inference_status", "failed"),
            "error": classification.error,
        }
        logger.warning("Classification unavailable: %s", classification.error)

    # 3. Segmentation and VQA only make sense where something was found.
    vqa_notes: list[str] = []
    # VQA is useful even with a classifier-only or detector-only result, so the
    # guard also accepts a successful classification.
    if detections or bbox or classification.success:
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
            evidence={
                "detection": detection.metadata,
                "classification": classification.metadata,
                **({"segmentation": payload["segmentation"]} if "segmentation" in payload else {}),
            },
        )
        # Stored even on failure so the bundle can report why (blocked, failed)
        # instead of collapsing every outcome to "absent".
        payload["vqa"] = vqa.metadata
        if vqa.success:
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

    # Evidence is assembled before the report so the report can render
    # contradictions and degraded state without re-running detection.
    builder = EvidenceBuilder(case_id=case_id, image_id=payload.get("image_id"), image_path=str(image))
    builder.add("detection", payload.get("detection"))
    builder.add("classification", payload.get("classification"))
    if "segmentation" in payload:
        builder.add("segmentation", payload["segmentation"])
    elif payload.get("segmentation_status"):
        builder.add("segmentation", {"inference_status": payload["segmentation_status"]["status"]})
    else:
        builder.add("segmentation", None, skipped=True)
    builder.add("vqa", payload.get("vqa"))

    bundle = builder.build()
    bundle.contradictions = detect_contradictions(bundle)

    # 5. The report is the deliverable.
    report = await _call(
        EndoReportTool(config),
        cwd,
        case_id=case_id,
        classification=payload.get("classification") or {},
        classification_status=payload.get("classification_status") or {},
        detection_status=payload.get("detection_status") or {},
        contradictions=[asdict(item) for item in bundle.contradictions],
        degraded=_is_degraded(bundle, True),
        detections=detections,
        segmentation=payload.get("segmentation") or {},
        segmentation_status=payload.get("segmentation_status") or {},
        vqa_notes=vqa_notes,
        gpu=gpu,
    )
    # A failed report must not discard the analysis that already succeeded.
    if report.success:
        payload["report"] = report.metadata
        payload["priority"] = report.metadata.get("priority")
        payload["requires_specialist_review"] = report.metadata.get(
            "requires_specialist_review", needs_review or label in HIGH_PRIORITY_LABELS
        )
        payload["report_markdown"] = report.metadata.get("report_markdown", "")
        payload["report_status"] = {"status": "ok"}
    else:
        payload["report"] = {}
        payload["report_status"] = {"status": "failed", "error": report.error}
        payload["report_markdown"] = None
        payload["priority"] = None
        payload["requires_specialist_review"] = needs_review
        logger.warning("Report generation failed: %s", report.error)

    payload["degraded"] = _is_degraded(
        bundle, (payload.get("report_status") or {}).get("status") == "ok"
    )
    bundle.degraded = payload["degraded"]
    payload["evidence"] = bundle.to_dict()
    payload["evidence_summary"] = render_summary(bundle)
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

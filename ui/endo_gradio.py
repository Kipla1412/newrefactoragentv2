"""Real-time Gradio playground for the endoscopy detect and classify tools.

Run without adding a dependency:

    uv run --with gradio python ui/endo_gradio.py

Or, to keep Gradio permanently in the project:

    uv add gradio && uv run python ui/endo_gradio.py

Each click runs the real tools against a live Modal sandbox, so the first call after
an image change is slow (the image is built once and then cached) and every click
costs sandbox time. ``gpu=None`` keeps it on CPU, which needs no GPU billing.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import tempfile
from typing import Any

import gradio as gr
from PIL import Image, ImageDraw

from config.config import Config
from tools.base import ToolInvocation
from tools.builtin.endo_classify_tool import EndoClassifyTool
from tools.builtin.endo_detect_tool import EndoDetectTool
from tools.builtin.endo_segment_tool import EndoSegmentTool
from tools.builtin.endo_vqa_tool import EndoVQATool
from tools.builtin.endo_report_tool import EndoReportTool
from dataclasses import asdict

from customagents.endoscopy.evidence import EvidenceBuilder, render_summary
from customagents.endoscopy.endo_triage_workflow import _is_degraded

#: Human labels for the classifier's fixed output order.
CLASS_LABELS = ("Adenoma", "Cancer", "Normal", "Polyp")

#: Border colour per class when drawing detections.
BOX_COLOURS = {
    "Adenoma": (220, 40, 40),
    "Cancer": (150, 0, 0),
    "Polyp": (240, 140, 0),
    "Normal": (40, 160, 60),
}


def _tool_params(gpu: str | None, **extra: Any) -> dict[str, Any]:
    """Build tool params, always pinning the sandbox to CPU or a T4."""
    return {"gpu": None if gpu == "CPU" else "T4", **extra}


def _draw_boxes(image_path: str, detections: list[dict[str, Any]]) -> str:
    """Render detections onto a copy of the image and return the new path."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for detection in detections:
        bbox = detection.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(value) for value in bbox)
        label = str(detection.get("label", "lesion"))
        colour = BOX_COLOURS.get(label, (0, 120, 220))
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=4)
        draw.text((x1 + 6, max(y1 - 14, 4)), f"{label} {detection.get('confidence', 0):.2f}", fill=colour)

    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    image.save(handle.name)
    return handle.name


def _parse_labels(text: str) -> list[str] | None:
    """Split a comma-separated label list, or None when it is blank."""
    if not text or not text.strip():
        return None
    labels = [part.strip() for part in text.split(",") if part.strip()]
    return labels or None


def _best_bbox(detections: list[dict[str, Any]]) -> list[int] | None:
    """The bounding box of the most confident detection, if any."""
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


async def _run(
    image_path: str,
    gpu: str,
    do_detect: bool,
    do_classify: bool,
    labels_text: str,
    crop_to_detection: bool,
    do_segment: bool = False,
    question: str = "",
    do_vqa: bool = False,
    allow_external: bool = False,
) -> tuple[Any, ...]:
    """Run the selected tools against one image.

    Detect and classify are independent, so they run concurrently — unless
    "crop to detection" is on, where classify needs the most confident box from
    detect and therefore has to wait for it.
    """
    if not image_path:
        return None, {}, "Upload an endoscopy frame first.", "", "", None, None, None, None
    if not do_detect and not do_classify:
        return None, {}, "Select at least one tool.", "", "", None, None, None, None

    config = Config()
    cwd = pathlib.Path.cwd()
    labels = _parse_labels(labels_text)

    def invocation(**params: Any) -> ToolInvocation:
        return ToolInvocation(
            params=_tool_params(gpu, image_path=image_path, **params), cwd=cwd
        )

    outcome: dict[str, Any] = {}
    bbox: list[int] | None = None

    if do_detect and do_classify and crop_to_detection:
        outcome["detect"] = await EndoDetectTool(config).execute(invocation())
        if getattr(outcome["detect"], "success", False):
            bbox = _best_bbox(outcome["detect"].metadata.get("detections") or [])

        classify_params: dict[str, Any] = {"bbox": bbox}
        if labels:
            classify_params["labels"] = labels
        outcome["classify"] = await EndoClassifyTool(config).execute(
            invocation(**classify_params)
        )
    else:
        tasks: dict[str, Any] = {}
        if do_detect:
            tasks["detect"] = EndoDetectTool(config).execute(invocation())
        if do_classify:
            params = {"labels": labels} if labels else {}
            tasks["classify"] = EndoClassifyTool(config).execute(invocation(**params))

        names = list(tasks)
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        outcome = dict(zip(names, results))

    seg_overlay: str | None = None
    seg_metadata: dict[str, Any] | None = None
    if do_segment:
        seg = await EndoSegmentTool(config).execute(
            invocation(**({"bbox": bbox} if bbox else {}))
        )
        if seg.success:
            seg_overlay = seg.metadata.get("overlay_path")
            seg_metadata = seg.metadata
            notes_prefix = (
                f"segment: {seg.metadata['mask_pixels']} px, "
                f"{seg.metadata['coverage_percent']}% coverage, "
                f"{seg.metadata['num_regions']} region(s), "
                f"threshold={seg.metadata.get('threshold')} "
                f"({seg.metadata.get('threshold_source')}), "
                f"preprocessing_verified={seg.metadata.get('preprocessing_verified')}"
            )
        else:
            notes_prefix = (
                f"segment: {seg.metadata.get('inference_status')} — "
                f"{(seg.error or '')[:140]}"
            )
    else:
        notes_prefix = None

    annotated: str | None = None
    probabilities: dict[str, float] = {}
    notes: list[str] = []
    if notes_prefix:
        notes.append(notes_prefix)
    raw: dict[str, Any] = {}

    for name, result in outcome.items():
        if isinstance(result, BaseException):
            notes.append(f"{name}: raised {result}")
            continue

        raw[name] = {"success": result.success, **result.metadata}
        if not result.success:
            notes.append(f"{name} failed: {result.error}")
            continue

        if name == "detect":
            detections = result.metadata.get("detections") or []
            annotated = _draw_boxes(image_path, detections)
            notes.append(
                f"detect: status={result.metadata.get('inference_status')}, "
                f"{result.metadata.get('count', 0)} candidate(s), "
                f"used_checkpoint={result.metadata.get('used_checkpoint')}, "
                f"device={result.metadata.get('device')}"
            )
        else:
            raw_probabilities = result.metadata.get("probabilities") or {}
            probabilities = {
                str(label): float(value)
                for label, value in (
                    raw_probabilities.items()
                    if isinstance(raw_probabilities, dict)
                    else zip(CLASS_LABELS, raw_probabilities)
                )
            }
            if result.metadata.get("requires_specialist_review"):
                notes.append("classify: specialist review required")
            notes.append(
                f"classify: status={result.metadata.get('inference_status')}, "
                f"label_source={result.metadata.get('label_source')}, "
                f"index={result.metadata.get('predicted_class_index')}, "
                f"used_checkpoint={result.metadata.get('used_checkpoint')} "
                f"({result.metadata.get('matched_keys', '?')}/"
                f"{result.metadata.get('total_keys', '?')} tensors, "
                f"{result.metadata.get('architecture', '?')}), "
                f"device={result.metadata.get('device')}"
            )
            if bbox:
                notes.append(f"classify: cropped to detection bbox {bbox}")

    vqa_answer: str | None = None
    vqa_metadata: dict[str, Any] | None = None
    if do_vqa:
        # Explicit, per-run consent: the gate is enabled only for this request and
        # only when the operator ticks the box.
        config.endoscopy.vqa.enabled = True
        config.endoscopy.vqa.allow_external_calls = bool(allow_external)

        evidence: dict[str, Any] = {}
        if "detect" in outcome and getattr(outcome["detect"], "success", False):
            evidence["detection"] = outcome["detect"].metadata
        if "classify" in outcome and getattr(outcome["classify"], "success", False):
            evidence["classification"] = outcome["classify"].metadata
        if seg_metadata:
            evidence["segmentation"] = {**seg_metadata, "overlay_path": seg_overlay}

        vqa = await EndoVQATool(config).execute(
            invocation(
                question=question or "Describe what is visible.",
                evidence=evidence,
            )
        )
        vqa_metadata = vqa.metadata
        vqa_answer = vqa.metadata.get("answer") or (
            f"**VQA {vqa.metadata.get('vqa_status')}** — {vqa.error}"
        )

    # Evidence summary: statuses only, never raw metadata and never the image
    # path, so the panel cannot leak sensitive values.
    builder = EvidenceBuilder(
        image_id=pathlib.Path(image_path).stem, image_path=None
    )
    for stage, key in (("detection", "detect"), ("classification", "classify")):
        result = outcome.get(key)
        builder.add(
            stage,
            result.metadata if result is not None and getattr(result, "success", False) else None,
        )
    builder.add("segmentation", seg_metadata, skipped=not do_segment)
    builder.add("vqa", vqa_metadata, skipped=not do_vqa)
    ui_bundle = builder.build()
    # Reuse the workflow's own definition rather than re-deriving it here; the UI
    # does not run a report stage, so it passes report_ok=True.
    ui_bundle.degraded = _is_degraded(ui_bundle, True)
    evidence_md = render_summary(ui_bundle)

    det_meta = (outcome.get("detect").metadata
                if outcome.get("detect") is not None and outcome["detect"].success else {})
    cls_meta = (outcome.get("classify").metadata
                if outcome.get("classify") is not None and outcome["classify"].success else {})
    report_notes: list[str] = []
    if vqa_metadata and vqa_metadata.get("vqa_status") not in (None, "ok"):
        report_notes.append(f"VQA {vqa_metadata.get('vqa_status')}")

    report = await EndoReportTool(config).execute(invocation(
        classification=cls_meta,
        classification_status={
            "status": "ok" if cls_meta else cls_meta.get("inference_status", "failed")},
        detection_status={
            "status": "ok" if det_meta else "failed"},
        detections=det_meta.get("detections") or [],
        segmentation=seg_metadata or {},
        segmentation_status={
            "status": "ok" if seg_metadata else ("skipped" if not do_segment else "failed")},
        contradictions=[asdict(item) for item in ui_bundle.contradictions],
        degraded=bool(ui_bundle.degraded),
        vqa_notes=report_notes,
    ))
    report_md = (report.metadata.get("report_markdown") if report.success
                 else f"**Report unavailable** — {report.error}")

    verdict = _verdict(outcome, probabilities)
    return (
        annotated,
        probabilities,
        verdict,
        "\n".join(notes),
        json.dumps(raw, indent=2, default=str),
        seg_overlay,
        vqa_answer,
        evidence_md,
        report_md,
    )


def _verdict(outcome: dict[str, Any], probabilities: dict[str, float]) -> str:
    """A plain-language read of the run, driven by the tools' inference status."""
    lines: list[str] = []

    failed = {
        name: result
        for name, result in outcome.items()
        if isinstance(result, BaseException) or not getattr(result, "success", False)
    }
    for name, result in failed.items():
        status = (
            result.metadata.get("inference_status")
            if not isinstance(result, BaseException)
            else "raised"
        )
        detail = getattr(result, "error", None) or "no detail"
        lines.append(f"**{name} did not run** (`{status}`) — {detail}")

    if probabilities:
        label = max(probabilities, key=probabilities.get)
        confidence = probabilities[label]
        lines.append(f"Predicted **{label}** at {confidence:.0%} confidence.")
        top_two = sorted(probabilities.values(), reverse=True)[:2]
        if len(top_two) == 2 and abs(top_two[0] - top_two[1]) < 0.05:
            lines.append("The top two classes are nearly tied — treat this as inconclusive.")
        if label in {"Adenoma", "Cancer"}:
            lines.append("High-risk class predicted: route to specialist review.")

    placeholder = [
        name
        for name, result in outcome.items()
        if getattr(result, "success", False)
        and result.metadata.get("label_source") == "placeholder"
    ]
    if placeholder:
        lines.append(
            f"Label names are placeholders for: {', '.join(sorted(placeholder))}. "
            "The checkpoint stores no class names — supply the training label order "
            "in the Class names box to display semantic classes."
        )

    succeeded_without_weights = [
        name
        for name, result in outcome.items()
        if name not in failed
        and getattr(result, "success", False)
        and not result.metadata.get("used_checkpoint")
    ]
    if succeeded_without_weights:
        lines.append(
            f"No checkpoint loaded for: {', '.join(sorted(succeeded_without_weights))}."
        )

    return "\n\n".join(lines) or "No selected tool produced a result."


def build_demo() -> gr.Blocks:
    """The Gradio interface."""
    with gr.Blocks(title="Endoscopy · detect & classify") as demo:
        gr.Markdown(
            "# Endoscopy — detect & classify\n"
            "Runs the real tools in ephemeral Modal sandboxes. "
            "The first run after a change builds the image and takes a few minutes."
        )

        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Endoscopy frame", type="filepath", height=360)
                gpu = gr.Radio(
                    ["CPU", "T4"],
                    value="CPU",
                    label="Sandbox",
                    info="T4 requires a payment method on the Modal account.",
                )
                with gr.Row():
                    do_detect = gr.Checkbox(value=True, label="endo_detect (YOLO)")
                    do_classify = gr.Checkbox(value=True, label="endo_classify (ViT)")
                question = gr.Textbox(
                    label="Ask a question about this frame (VQA)",
                    placeholder="Describe the visible lesion: colour, surface, border.",
                    lines=2,
                )
                with gr.Row():
                    do_vqa = gr.Checkbox(value=False, label="Run VQA")
                    allow_external = gr.Checkbox(
                        value=False,
                        label="Allow sending the image to OpenAI",
                        info="Required. The frame leaves this machine when ticked.",
                    )
                do_segment = gr.Checkbox(
                    value=False,
                    label="endo_segment (CMUNeXt)",
                    info="Adds a sandbox run (~15 s). Preprocessing unverified; overlay only.",
                )
                crop = gr.Checkbox(
                    value=False,
                    label="Crop classification to the top detection",
                    info="Runs detect first, then classifies the lesion box instead of the whole frame.",
                )
                labels = gr.Textbox(
                    label="Class names (optional, comma separated, in head order)",
                    placeholder="dyed-lifted-polyps, dyed-resection-margins, esophagitis, "
                    "normal-cecum, normal-pylorus, normal-z-line, polyps, ulcerative-colitis",
                    lines=2,
                )
                run = gr.Button("Run", variant="primary")

            with gr.Column():
                annotated = gr.Image(label="Detections", height=360)
                probabilities = gr.Label(label="Classification", num_top_classes=4)
                seg_overlay = gr.Image(label="Segmentation overlay", height=320)
                vqa_answer = gr.Markdown(label="VQA answer")
                evidence_panel = gr.Markdown(label="Evidence summary")
                report_panel = gr.Markdown(label="Triage report")
                verdict = gr.Markdown()
                notes = gr.Textbox(label="Run notes", lines=4)
                raw = gr.Code(label="Raw metadata", language="json", lines=10)

        outputs = [annotated, probabilities, verdict, notes, raw, seg_overlay, vqa_answer,
           evidence_panel, report_panel]

        run.click(
            lambda path, device, detect, classify, names, crop_box, segment, q, vqa_on, external: asyncio.run(
                _run(path, device, detect, classify, names, crop_box, segment, q, vqa_on, external)
            ),
            inputs=[image, gpu, do_detect, do_classify, labels, crop, do_segment,
                    question, do_vqa, allow_external],
            outputs=outputs,
        )

    return demo


if __name__ == "__main__":
    build_demo().queue().launch()

"""Typed evidence for the endoscopy workflow.

The four tools return independent metadata dicts with different status
vocabularies (``inference_status`` vs ``vqa_status``). This module normalises them
into one structure without touching any tool.

Two invariants:

* ``raw`` is always the tool's original dict, unmodified.
* ``observed`` is derived from status alone — a failed stage is never rendered as a
  zero or an empty list that could be read as a finding.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

STAGES = ("detection", "classification", "segmentation", "vqa")

TOOL_NAMES = {
    "detection": "endo_detect",
    "classification": "endo_classify",
    "segmentation": "endo_segment",
    "vqa": "endo_vqa",
}

NORMALIZED_STATUSES = ("ok", "missing", "failed", "blocked", "skipped")

#: Raw statuses that mean "the artifact or result is absent" rather than "it broke".
_MISSING_RAW = frozenset({"checkpoint_missing", "config_missing"})


def normalize_status(status_detail: str | None, *, skipped: bool = False) -> str:
    """Map a tool-specific status to ``ok|missing|failed|blocked|skipped``.

    Only an explicit ``ok`` maps to ``ok``: a failure can never become a success.

    Args:
        status_detail: Original status string, or None when no metadata exists.
        skipped: The stage was deliberately not attempted.

    Returns:
        The normalized status.
    """
    if skipped:
        return "skipped"
    if status_detail is None:
        return "missing"
    if status_detail == "ok":
        return "ok"
    if status_detail == "blocked":
        return "blocked"
    if status_detail == "skipped":
        return "skipped"
    if status_detail in _MISSING_RAW:
        return "missing"
    return "failed"


@dataclass(frozen=True)
class Contradiction:
    """Two stages disagree. Recorded, never auto-resolved."""

    kind: str
    detail: str
    stages: tuple[str, ...] = ()


@dataclass
class ModelProvenance:
    """What produced a stage's numbers."""

    name: str | None = None
    version: str | None = None
    #: Verified identity only (e.g. tensor match counts). Never a bare path.
    checkpoint: str | None = None
    #: Where the artifact lives. A path, deliberately kept separate.
    checkpoint_path: str | None = None
    device: str | None = None
    latency_ms: float | None = None
    preprocessing_verified: bool | None = None
    threshold: float | None = None
    threshold_source: str | None = None


@dataclass
class StageEvidence:
    """One tool's contribution to a case."""

    stage: str
    tool: str
    status: str
    status_detail: str | None
    observed: bool
    summary: dict[str, Any] = field(default_factory=dict)
    uncertainty: list[str] = field(default_factory=list)
    model: ModelProvenance = field(default_factory=ModelProvenance)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceBundle:
    """Everything known about one case, with provenance."""

    evidence_id: str
    created_utc: str
    case_id: str | None = None
    image_id: str | None = None
    image_path: str | None = None
    stages: dict[str, StageEvidence] = field(default_factory=dict)
    contradictions: list[Contradiction] = field(default_factory=list)
    #: True when a required stage failed or was unavailable. None means the
    #: producer did not supply the flag; the renderer then says nothing.
    degraded: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceBuilder:
    """Turn tool metadata into :class:`StageEvidence` without altering it.

    Example:
        builder = EvidenceBuilder(case_id="END-1", image_id="frame")
        builder.add("detection", detect_metadata)
        builder.add("vqa", vqa_metadata)
        bundle = builder.build()
    """

    def __init__(
        self,
        *,
        case_id: str | None = None,
        image_id: str | None = None,
        image_path: str | None = None,
    ) -> None:
        self._case_id = case_id
        self._image_id = image_id
        self._image_path = image_path
        self._stages: dict[str, StageEvidence] = {}

    def add(
        self,
        stage: str,
        metadata: dict[str, Any] | None,
        *,
        skipped: bool = False,
        tool: str | None = None,
    ) -> StageEvidence:
        """Record one stage.

        ``metadata=None`` means the stage produced no result (``missing``), while
        ``skipped=True`` means it was deliberately not run. The original dict is
        kept under ``raw`` by reference and is never mutated.

        Raises:
            ValueError: for an unknown stage name.
        """
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

        raw: dict[str, Any] = metadata if isinstance(metadata, dict) else {}
        present = [
            raw[key]
            for key in ("vqa_status", "inference_status", "status")
            if isinstance(raw.get(key), str)
        ]
        status_detail: str | None = present[0] if present else None
        # Conflicting fields: the failing one wins, so a stray "ok" can never
        # upgrade a failed stage into an observed one.
        if status_detail == "ok":
            conflict = next(
                (value for value in present[1:] if normalize_status(value) != "ok"), None
            )
            if conflict is not None:
                status_detail = conflict

        status = normalize_status(status_detail, skipped=skipped)
        if skipped:
            status_detail = status_detail or "skipped"

        evidence = StageEvidence(
            stage=stage,
            tool=tool or TOOL_NAMES[stage],
            status=status,
            status_detail=status_detail,
            observed=status == "ok",
            summary=self._summary(stage, raw) if status == "ok" else {},
            uncertainty=self._uncertainty(stage, raw) if status == "ok" else [],
            model=self._provenance(stage, raw),
            raw=raw,
        )
        self._stages[stage] = evidence
        return evidence

    def build(self) -> EvidenceBundle:
        """Produce the bundle. Missing stages are simply absent from ``stages``."""
        return EvidenceBundle(
            evidence_id=uuid.uuid4().hex,
            created_utc=datetime.now(timezone.utc).isoformat(),
            case_id=self._case_id,
            image_id=self._image_id,
            image_path=self._image_path,
            stages=dict(self._stages),
        )

    # ------------------------------------------------------------------ #
    # Per-stage projections. Values are copied verbatim or omitted; nothing
    # is synthesised.
    # ------------------------------------------------------------------ #

    @staticmethod
    def _summary(stage: str, raw: dict[str, Any]) -> dict[str, Any]:
        if stage == "detection":
            return {"count": raw.get("count", 0), "detections": raw.get("detections") or []}
        if stage == "classification":
            return {
                key: raw.get(key)
                for key in (
                    "predicted_label",
                    "predicted_class_index",
                    "confidence",
                    "probabilities",
                    "label_source",
                    "requires_specialist_review",
                )
                if key in raw
            }
        if stage == "segmentation":
            return {
                key: raw.get(key)
                for key in (
                    "mask_pixels",
                    "coverage_percent",
                    "mask_bbox",
                    "num_regions",
                    "mask_produced",
                    "overlay_path",
                )
                if key in raw
            }
        if stage == "vqa":
            return {
                key: raw.get(key)
                for key in (
                    "answer",
                    "observations",
                    "model_evidence",
                    "missing",
                    "evidence_refs",
                )
                if key in raw
            }
        return {}

    @staticmethod
    def _uncertainty(stage: str, raw: dict[str, Any]) -> list[str]:
        notes: list[str] = []
        if raw.get("preprocessing_verified") is False:
            notes.append("preprocessing is not verified against the upstream pipeline")
        if raw.get("label_source") == "placeholder":
            notes.append("class names are placeholders, not verified labels")
        if raw.get("threshold_source") == "project_choice":
            notes.append("threshold is a project-level choice, not a checkpoint setting")
        if stage == "vqa" and isinstance(raw.get("uncertainty"), list):
            notes.extend(str(item) for item in raw["uncertainty"])
        if stage == "detection" and raw.get("rejected_detections"):
            notes.append(f"{len(raw['rejected_detections'])} detection(s) were rejected as invalid")
        return notes

    @staticmethod
    def _provenance(stage: str, raw: dict[str, Any]) -> ModelProvenance:
        path = raw.get("weight_path")
        # A path proves only "a file was named here", not which artifact was loaded.
        # Identity is claimed only when the tool reported a real check.
        identity = None
        if raw.get("matched_keys") is not None and raw.get("total_keys") is not None:
            identity = f"{raw.get('matched_keys')}/{raw.get('total_keys')} tensors matched"
        latency = raw.get("inference_ms")
        if latency is None:
            latency = raw.get("latency_ms")
        return ModelProvenance(
            name=raw.get("model_name") or raw.get("model"),
            version=raw.get("model_version") or raw.get("checkpoint_epoch"),
            checkpoint=identity,
            checkpoint_path=path,
            device=raw.get("device"),
            latency_ms=latency,
            preprocessing_verified=raw.get("preprocessing_verified"),
            threshold=raw.get("threshold"),
            threshold_source=raw.get("threshold_source"),
        )


_STATUS_LABEL = {"ok": "ok", "missing": "missing", "failed": "failed",
                 "blocked": "blocked", "skipped": "skipped"}


def render_summary(bundle: EvidenceBundle) -> str:
    """Markdown evidence table. Unobserved stages never render as 0 or 0.0%."""
    rows = ["| Stage | Status | Observed | Key evidence | Uncertainty |",
            "|---|---|---|---|---|"]

    for stage in STAGES:
        evidence = bundle.stages.get(stage)
        if evidence is None:
            rows.append("| " + stage + " | not run | no | - | - |")
            continue

        if evidence.observed:
            summary = evidence.summary
            if stage == "detection":
                detail = str(summary.get("count", "?")) + " detection(s)"
            elif stage == "classification":
                parts = []
                if summary.get("predicted_label") is not None:
                    parts.append(str(summary.get("predicted_label")))
                if summary.get("confidence") is not None:
                    parts.append("confidence " + str(summary.get("confidence")))
                if summary.get("label_source"):
                    parts.append("labels: " + str(summary.get("label_source")))
                detail = " | ".join(parts) if parts else "-"
            elif stage == "segmentation":
                detail = (str(summary.get("coverage_percent")) + "% ("
                          + str(summary.get("mask_pixels")) + " px)")
            else:
                answer = str(summary.get("answer") or "").strip()
                detail = answer[:80] + ("..." if len(answer) > 80 else "")
        else:
            detail = "-"

        identity = evidence.model.checkpoint or (
            "path only" if evidence.model.checkpoint_path else "unavailable")
        notes = "; ".join(evidence.uncertainty) if evidence.uncertainty else "-"
        if identity != "unavailable":
            notes = (notes + "; checkpoint: " + identity) if notes != "-" else ("checkpoint: " + identity)

        rows.append("| " + stage + " | " + _STATUS_LABEL.get(evidence.status, evidence.status)
                    + " | " + ("yes" if evidence.observed else "no")
                    + " | " + detail + " | " + notes + " |")

    return chr(10).join(_render_degraded(bundle) + rows + _render_contradictions(bundle))


# --------------------------------------------------------------------------- #
# Deterministic contradiction detection. No LLM, no clinical judgement.
# --------------------------------------------------------------------------- #

#: Class labels that indicate a lesion was predicted (verified Kvasir vocabulary
#: plus the AFACNet labels).
LESION_LABELS = frozenset({"polyps", "polyp", "adenoma", "cancer",
                           "dyed-lifted-polyps", "dyed-resection-margins",
                           "ulcerative-colitis"})

#: Class labels that indicate normal tissue.
NORMAL_LABELS = frozenset({"normal", "normal-cecum", "normal-pylorus", "normal-z-line"})

#: Phrases in a VQA narrative that assert nothing abnormal was seen.
_NO_FINDING_PHRASES = ("no lesion", "no polyp", "no abnormality", "nothing abnormal",
                       "appears normal", "no obvious lesion")


def detect_contradictions(bundle: EvidenceBundle) -> list[Contradiction]:
    """Compare observed stages and record disagreements.

    Only stages with ``observed is True`` are considered, so a missing, blocked,
    skipped or failed stage never produces a false conflict. The detector reports
    without deciding which stage is right, and never asserts a diagnosis.
    """
    found: list[Contradiction] = []
    stages = bundle.stages

    detection = stages.get("detection")
    classification = stages.get("classification")
    segmentation = stages.get("segmentation")
    vqa = stages.get("vqa")

    count = None
    if detection is not None and detection.observed:
        count = detection.summary.get("count")

    label = None
    if classification is not None and classification.observed:
        raw_label = classification.summary.get("predicted_label")
        label = str(raw_label).strip().lower() if raw_label is not None else None

    if count is not None and label is not None:
        if count == 0 and label in LESION_LABELS:
            found.append(Contradiction(
                kind="contradiction",
                detail=("detection reported no lesions but classification predicted "
                        + label + "; the two models disagree."),
                stages=("detection", "classification"),
            ))
        if count > 0 and label in NORMAL_LABELS:
            found.append(Contradiction(
                kind="contradiction",
                detail=("detection found " + str(count) + " lesion(s) but classification "
                        "predicted the normal class " + label + "."),
                stages=("detection", "classification"),
            ))

    if count is not None and count > 0:
        if segmentation is None or not segmentation.observed:
            status = ((segmentation.status_detail or segmentation.status)
                      if segmentation else "missing")
            found.append(Contradiction(
                kind="incomplete_assessment",
                detail=("detection found " + str(count) + " lesion(s) but segmentation is "
                        + status + "; extent was not measured."),
                stages=("detection", "segmentation"),
            ))

    if vqa is not None and vqa.observed:
        narrative = " ".join(
            str(text) for text in (
                [vqa.summary.get("answer") or ""] + list(vqa.summary.get("observations") or [])
            )
        ).lower()
        says_nothing = any(phrase in narrative for phrase in _NO_FINDING_PHRASES)
        structured_positive = (count or 0) > 0 or (label in LESION_LABELS)
        if says_nothing and structured_positive:
            found.append(Contradiction(
                kind="requires_review",
                detail=("VQA narrative reports no finding while structured tools report a "
                        "lesion; for human review — neither source is automatically "
                        "preferred."),
                stages=("vqa", "detection" if (count or 0) > 0 else "classification"),
            ))

    return found


_CONTRADICTION_TITLES = {
    "contradiction": "Contradiction",
    "incomplete_assessment": "Incomplete assessment",
    "requires_review": "Requires review",
}

NO_CONTRADICTION_NOTE = (
    "No contradictions detected by the configured rules. This is not a statement "
    "that the image is clinically normal."
)


def _render_contradictions(bundle: EvidenceBundle) -> list[str]:
    """Render recorded conflicts. Reads the bundle only; never re-detects."""
    items = getattr(bundle, "contradictions", None)
    lines = ["", "**Evidence conflicts**", ""]

    if not items:
        lines.append(NO_CONTRADICTION_NOTE)
        return lines

    for item in items:
        if isinstance(item, dict):
            kind = item.get("kind")
            detail = item.get("detail")
            stages = item.get("stages")
        else:
            kind = getattr(item, "kind", None)
            detail = getattr(item, "detail", None)
            stages = getattr(item, "stages", None)

        kind = str(kind) if kind else "unknown"
        title = _CONTRADICTION_TITLES.get(kind, kind)
        detail = str(detail) if detail else "no explanation recorded"
        if isinstance(stages, (list, tuple)) and stages:
            stages_text = ", ".join(str(stage) for stage in stages)
        else:
            stages_text = "unspecified"

        lines.append("- **" + title + "** - " + detail + " _(stages: " + stages_text + ")_")

    return lines


DEGRADED_TRUE_NOTE = (
    "**Assessment status: INCOMPLETE** — one or more required workflow stages did "
    "not complete. Findings below are partial."
)
DEGRADED_FALSE_NOTE = (
    "**Assessment status:** all required workflow stages completed."
)


def _render_degraded(bundle: EvidenceBundle) -> list[str]:
    """Banner for the workflow's own degraded flag.

    Only a real boolean is rendered; a missing or malformed value produces
    nothing rather than a guess.
    """
    flag = getattr(bundle, "degraded", None)
    if flag is True:
        return [DEGRADED_TRUE_NOTE, ""]
    if flag is False:
        return [DEGRADED_FALSE_NOTE, ""]
    return []

"""Step 2 — endoscopy evidence schema and builder."""

from __future__ import annotations

import pytest

from customagents.endoscopy.evidence import (
    Contradiction,
    EvidenceBuilder,
    EvidenceBundle,
    ModelProvenance,
    StageEvidence,
    normalize_status,
)


def _builder():
    return EvidenceBuilder(case_id="END-1", image_id="img-7", image_path="/tmp/x.jpg")


def test_successful_stage_preserves_values():
    meta = {
        "inference_status": "ok",
        "model_name": "kvasir_vit_cls.bin",
        "architecture": "vit_b_16/8",
        "predicted_label": "polyps",
        "predicted_class_index": 6,
        "confidence": 0.62,
        "label_source": "checkpoint_config",
        "requires_specialist_review": True,
        "weight_path": "/weights/kvasir_vit_cls.bin",
        "matched_keys": 152,
        "total_keys": 152,
        "device": "cpu",
        "inference_ms": 120.5,
    }
    ev = _builder().add("classification", meta)
    assert isinstance(ev, StageEvidence)
    assert ev.status == "ok"
    assert ev.status_detail == "ok"
    assert ev.observed is True
    assert ev.summary["predicted_label"] == "polyps"
    assert ev.summary["confidence"] == 0.62
    assert ev.model.name == "kvasir_vit_cls.bin"
    assert ev.model.checkpoint == "152/152 tensors matched"
    assert ev.model.checkpoint_path == "/weights/kvasir_vit_cls.bin"
    assert ev.model.device == "cpu"
    assert ev.model.latency_ms == 120.5


def test_missing_metadata_is_not_a_finding():
    ev = _builder().add("detection", None)
    assert ev.status == "missing"
    assert ev.status_detail is None
    assert ev.observed is False
    assert ev.summary == {}
    assert ev.raw == {}


def test_checkpoint_missing_normalizes_to_missing():
    ev = _builder().add("segmentation", {"inference_status": "checkpoint_missing"})
    assert ev.status == "missing"
    assert ev.status_detail == "checkpoint_missing"
    assert ev.observed is False


def test_failed_stage_never_becomes_success():
    ev = _builder().add("detection", {
        "inference_status": "failed", "error": "boom", "count": 0, "detections": []
    })
    assert ev.status == "failed"
    assert ev.observed is False
    assert ev.summary == {}, "a failed stage must not expose zeros as a finding"
    assert ev.raw["error"] == "boom"


def test_blocked_vqa_is_distinct_from_failed():
    ev = _builder().add("vqa", {"vqa_status": "blocked", "answer": None})
    assert ev.status == "blocked"
    assert ev.status_detail == "blocked"
    assert ev.observed is False
    assert ev.summary == {}


def test_skipped_segmentation():
    ev = _builder().add("segmentation", None, skipped=True)
    assert ev.status == "skipped"
    assert ev.status_detail == "skipped"
    assert ev.observed is False


def test_missing_model_provenance_is_tolerated():
    ev = _builder().add("classification", {"inference_status": "ok", "predicted_label": "class_3"})
    assert isinstance(ev.model, ModelProvenance)
    assert ev.model.name is None
    assert ev.model.checkpoint is None
    assert ev.model.device is None
    assert ev.model.latency_ms is None
    assert ev.status == "ok"


def test_partial_bundle_contains_only_added_stages():
    builder = _builder()
    builder.add("detection", {"inference_status": "ok", "count": 2, "detections": []})
    builder.add("segmentation", {"inference_status": "checkpoint_missing"})
    bundle = builder.build()
    assert isinstance(bundle, EvidenceBundle)
    assert set(bundle.stages) == {"detection", "segmentation"}
    assert bundle.stages["segmentation"].status == "missing"
    assert "classification" not in bundle.stages


def test_original_metadata_is_preserved_unmodified():
    meta = {
        "inference_status": "ok",
        "predicted_label": "polyps",
        "confidence": 0.1,
        "custom_field": {"nested": [1, 2, 3]},
    }
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in meta.items()}
    ev = _builder().add("classification", meta)
    assert ev.raw is meta, "raw must be the original object, not a copy or rewrite"
    assert meta == before, "builder must not mutate the tool metadata"


def test_evidence_id_and_timestamp_generated():
    bundle = _builder().build()
    assert isinstance(bundle.evidence_id, str) and len(bundle.evidence_id) == 32
    assert bundle.created_utc.endswith("+00:00")
    other = _builder().build()
    assert other.evidence_id != bundle.evidence_id


def test_to_dict_is_json_friendly():
    builder = _builder()
    builder.add("detection", {"inference_status": "ok", "count": 1, "detections": []})
    payload = builder.build().to_dict()
    assert payload["case_id"] == "END-1"
    assert payload["stages"]["detection"]["status"] == "ok"
    assert payload["stages"]["detection"]["model"]["name"] is None


def test_normalize_status_table():
    assert normalize_status("ok") == "ok"
    assert normalize_status("blocked") == "blocked"
    assert normalize_status("skipped") == "skipped"
    assert normalize_status(None) == "missing"
    assert normalize_status("checkpoint_missing") == "missing"
    assert normalize_status("config_missing") == "missing"
    assert normalize_status("failed") == "failed"
    assert normalize_status("incompatible_checkpoint") == "failed"
    assert normalize_status("unparsed_response") == "failed"
    assert normalize_status("gpu_unavailable") == "failed"


def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="unknown stage"):
        _builder().add("report", {"status": "ok"})


def test_uncertainty_is_captured_only_from_evidence():
    ev = _builder().add("segmentation", {
        "inference_status": "ok", "mask_pixels": 7263, "coverage_percent": 11.082,
        "preprocessing_verified": False, "threshold": 0.5, "threshold_source": "project_choice",
    })
    assert any("preprocessing" in note for note in ev.uncertainty)
    assert any("threshold" in note for note in ev.uncertainty)
    assert ev.model.preprocessing_verified is False
    assert ev.model.threshold == 0.5
    assert ev.model.threshold_source == "project_choice"


def test_placeholder_labels_add_uncertainty():
    ev = _builder().add("classification", {
        "inference_status": "ok", "predicted_label": "class_0", "label_source": "placeholder",
    })
    assert any("placeholder" in note for note in ev.uncertainty)


def test_contradiction_type_exists():
    c = Contradiction(kind="empty_detection", detail="detector found nothing", stages=("detection",))
    assert c.kind == "empty_detection"

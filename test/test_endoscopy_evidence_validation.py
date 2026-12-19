"""Focused validation of the evidence schema (Step 2 review)."""

from __future__ import annotations

import itertools

import pytest

from customagents.endoscopy.evidence import (
    EvidenceBuilder,
    normalize_status,
    _MISSING_RAW,
)

STAGES = ("detection", "classification", "segmentation", "vqa")


# 1 ── status normalisation, unknown and conflicting fields -------------------


@pytest.mark.parametrize("raw,expected", [
    ("ok", "ok"),
    ("blocked", "blocked"),
    ("skipped", "skipped"),
    ("checkpoint_missing", "missing"),
    ("config_missing", "missing"),
    ("failed", "failed"),
    ("gpu_unavailable", "failed"),
    ("incompatible_checkpoint", "failed"),
    ("invalid_labels", "failed"),
    ("unparsed_response", "failed"),
    ("totally_unknown_status", "failed"),   # unknown defaults to failure, never ok
    ("OK", "failed"),                        # case-sensitive: no accidental success
    ("", "failed"),
    (None, "missing"),
])
def test_status_normalisation_table(raw, expected):
    assert normalize_status(raw) == expected


def test_unknown_status_is_never_treated_as_success():
    ev = EvidenceBuilder().add("detection", {"inference_status": "brand_new_status"})
    assert ev.status == "failed"
    assert ev.observed is False
    assert ev.status_detail == "brand_new_status"


def test_conflicting_status_fields_prefer_the_failure():
    ev = EvidenceBuilder().add("detection", {"inference_status": "ok", "status": "failed"})
    assert ev.status == "failed", "a stray ok must not upgrade a failure"
    assert ev.observed is False


def test_conflicting_with_missing_status_prefers_missing():
    ev = EvidenceBuilder().add("segmentation", {"inference_status": "ok", "status": "checkpoint_missing"})
    assert ev.status in {"missing", "failed"}
    assert ev.observed is False


def test_agreeing_status_fields_stay_ok():
    ev = EvidenceBuilder().add("vqa", {"vqa_status": "ok", "status": "ok"})
    assert ev.status == "ok" and ev.observed is True


def test_vqa_status_wins_over_generic_status_when_agreeing():
    ev = EvidenceBuilder().add("vqa", {"vqa_status": "blocked", "status": "blocked"})
    assert ev.status == "blocked"


# 2 ── raw preservation ------------------------------------------------------


def test_raw_is_the_original_object_and_is_not_mutated():
    meta = {"inference_status": "ok", "count": 3, "nested": {"a": [1, 2]}}
    snapshot = {"inference_status": "ok", "count": 3, "nested": {"a": [1, 2]}}
    ev = EvidenceBuilder().add("detection", meta)
    assert ev.raw is meta
    assert meta == snapshot
    assert ev.summary["count"] == 3


def test_builder_does_not_add_or_remove_keys():
    meta = {"inference_status": "ok", "predicted_label": "polyps"}
    EvidenceBuilder().add("classification", meta)
    assert set(meta) == {"inference_status", "predicted_label"}


def test_non_dict_metadata_is_treated_as_absent():
    for bad in (None, [], "text", 42):
        ev = EvidenceBuilder().add("detection", bad)  # type: ignore[arg-type]
        assert ev.raw == {}
        assert ev.status == "missing"
        assert ev.observed is False


# 3 ── no fabricated summaries ---------------------------------------------


@pytest.mark.parametrize("payload,status", [
    ({"inference_status": "failed", "count": 0, "detections": [], "confidence": 0.0}, "failed"),
    ({"inference_status": "checkpoint_missing", "count": 0}, "missing"),
    ({"inference_status": "gpu_unavailable"}, "failed"),
    ({"vqa_status": "blocked", "answer": None}, "blocked"),
    ({"vqa_status": "unparsed_response", "answer": "junk"}, "failed"),
])
def test_unobserved_stages_never_expose_a_summary(payload, status):
    ev = EvidenceBuilder().add("detection" if "vqa_status" not in payload else "vqa", payload)
    assert ev.status == status
    assert ev.observed is False
    assert ev.summary == {}
    assert ev.uncertainty == []


def test_skipped_stage_has_no_summary():
    ev = EvidenceBuilder().add("segmentation", None, skipped=True)
    assert ev.status == "skipped"
    assert ev.summary == {}


# 4 ── preprocessing verification stays explicit ----------------------------


def test_absent_preprocessing_flag_is_unknown_not_true():
    ev = EvidenceBuilder().add("classification", {"inference_status": "ok"})
    assert ev.model.preprocessing_verified is None
    assert ev.uncertainty == []


def test_false_preprocessing_flag_is_preserved_and_surfaces_uncertainty():
    ev = EvidenceBuilder().add("segmentation", {
        "inference_status": "ok", "mask_pixels": 10, "preprocessing_verified": False,
    })
    assert ev.model.preprocessing_verified is False
    assert any("preprocessing" in note for note in ev.uncertainty)


def test_true_preprocessing_flag_is_preserved():
    ev = EvidenceBuilder().add("segmentation", {
        "inference_status": "ok", "preprocessing_verified": True,
    })
    assert ev.model.preprocessing_verified is True
    assert ev.uncertainty == []


# 5 ── provenance never claims identity from a path -------------------------


def test_detection_path_alone_is_not_an_identity():
    ev = EvidenceBuilder().add("detection", {
        "inference_status": "ok", "count": 1,
        "weight_path": "/weights/yolov8_endo.pt",
    })
    assert ev.model.checkpoint is None, "a path proves nothing about the artifact"
    assert ev.model.checkpoint_path == "/weights/yolov8_endo.pt"


def test_segmentation_path_alone_is_not_an_identity():
    ev = EvidenceBuilder().add("segmentation", {
        "inference_status": "ok", "weight_path": "/weights/KvasirSEG.pth",
    })
    assert ev.model.checkpoint is None
    assert ev.model.checkpoint_path == "/weights/KvasirSEG.pth"


def test_verified_tensor_match_is_an_identity():
    ev = EvidenceBuilder().add("classification", {
        "inference_status": "ok", "weight_path": "/weights/kvasir_vit_cls.bin",
        "matched_keys": 152, "total_keys": 152,
    })
    assert ev.model.checkpoint == "152/152 tensors matched"
    assert ev.model.checkpoint_path == "/weights/kvasir_vit_cls.bin"


# 6 ── every combination of absent stages ----------------------------------


def _stage_metadata(stage):
    if stage == "detection":
        return {"inference_status": "ok", "count": 1, "detections": [{"label": "lesion"}]}
    if stage == "classification":
        return {"inference_status": "ok", "predicted_label": "polyps", "confidence": 0.6}
    if stage == "segmentation":
        return {"inference_status": "ok", "mask_pixels": 100, "coverage_percent": 1.5}
    return {"vqa_status": "ok", "answer": "visible lesion"}


@pytest.mark.parametrize("present", [
    combo for size in range(len(STAGES) + 1) for combo in itertools.combinations(STAGES, size)
])
def test_any_subset_of_stages_builds_a_valid_bundle(present):
    builder = EvidenceBuilder(case_id="END-1", image_id="img", image_path="/tmp/x.jpg")
    for stage in present:
        builder.add(stage, _stage_metadata(stage))
    bundle = builder.build()

    assert set(bundle.stages) == set(present)
    for stage in present:
        assert bundle.stages[stage].observed is True
        assert bundle.stages[stage].status == "ok"
    payload = bundle.to_dict()
    assert payload["evidence_id"]
    assert payload["created_utc"]


def test_bundle_ids_are_unique_across_builds():
    ids = {EvidenceBuilder().build().evidence_id for _ in range(20)}
    assert len(ids) == 20

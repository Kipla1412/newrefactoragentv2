"""Step 4 — deterministic contradictions and provider-payload sanitisation."""

from __future__ import annotations

import pytest

from customagents.endoscopy.evidence import (
    EvidenceBuilder,
    detect_contradictions,
)
from tools.builtin.endo_vqa_tool import _sanitize_evidence

DET = lambda n: {"inference_status": "ok", "count": n,
                 "detections": [{"label": "lesion", "confidence": 0.8,
                                 "bbox": [1, 2, 3, 4]}] * n,
                 "weight_path": "/weights/yolov8_endo.pt"}
CLS = lambda label: {"inference_status": "ok", "predicted_label": label,
                     "confidence": 0.62, "weight_path": "/weights/kvasir_vit_cls.bin"}
SEG_OK = {"inference_status": "ok", "mask_pixels": 100, "coverage_percent": 2.5}


def _bundle(**stages):
    builder = EvidenceBuilder(case_id="END-1")
    for name, meta in stages.items():
        builder.add(name, meta)
    return builder.build()


def _kinds(bundle):
    return [c.kind for c in detect_contradictions(bundle)]


def test_zero_detections_with_lesion_classification():
    found = detect_contradictions(_bundle(
        detection=DET(0), classification=CLS("polyps"), segmentation=SEG_OK))
    assert "contradiction" in [c.kind for c in found]
    assert found[0].stages == ("detection", "classification")


def test_positive_detection_with_normal_classification():
    found = detect_contradictions(_bundle(
        detection=DET(2), classification=CLS("normal-cecum"), segmentation=SEG_OK))
    assert [c.kind for c in found] == ["contradiction"]
    assert "normal-cecum" in found[0].detail


def test_positive_detection_with_missing_segmentation_is_incomplete_not_contradiction():
    found = detect_contradictions(_bundle(
        detection=DET(1), classification=CLS("polyps"),
        segmentation={"inference_status": "checkpoint_missing"}))
    assert [c.kind for c in found] == ["incomplete_assessment"]
    assert "checkpoint_missing" in found[0].detail


def test_blocked_vqa_creates_no_contradiction():
    found = detect_contradictions(_bundle(
        detection=DET(1), classification=CLS("polyps"), segmentation=SEG_OK,
        vqa={"vqa_status": "blocked"}))
    assert found == []


def test_failed_classification_creates_no_contradiction():
    found = detect_contradictions(_bundle(
        detection=DET(0),
        classification={"inference_status": "failed", "predicted_label": "polyps"},
        segmentation=SEG_OK))
    assert [c.kind for c in found] == []


def test_consistent_outputs_produce_nothing():
    found = detect_contradictions(_bundle(
        detection=DET(1), classification=CLS("polyps"), segmentation=SEG_OK))
    assert found == []


def test_vqa_narrative_conflict_requires_review():
    found = detect_contradictions(_bundle(
        detection=DET(1), classification=CLS("polyps"), segmentation=SEG_OK,
        vqa={"vqa_status": "ok", "answer": "There is no polyp visible in this frame."}))
    assert [c.kind for c in found] == ["requires_review"]
    assert found[0].stages[0] == "vqa"


def test_missing_evidence_produces_nothing():
    assert detect_contradictions(_bundle()) == []


def test_detection_does_not_mutate_metadata():
    meta = DET(1)
    detect_contradictions(_bundle(detection=meta, classification=CLS("polyps"),
                                  segmentation=SEG_OK))
    assert set(meta) == {"inference_status", "count", "detections", "weight_path"}


# --------------------------------------------------------------------------- #
# Provider payload sanitisation
# --------------------------------------------------------------------------- #


def test_sensitive_fields_are_stripped():
    safe = _sanitize_evidence({
        "detection": {"inference_status": "ok", "count": 1, "weight_path": "/weights/y.pt",
                      "device": "cpu", "inference_ms": 12.0,
                      "detections": [{"label": "lesion", "confidence": 0.8,
                                      "bbox": [1, 2, 3, 4], "class_id": 0,
                                      "bbox_format": "xyxy_pixels"}]},
        "classification": {"inference_status": "ok", "predicted_label": "polyps",
                           "confidence": 0.6, "weight_path": "/weights/k.bin",
                           "matched_keys": 152, "total_keys": 152, "device": "cpu"},
        "segmentation": {"inference_status": "ok", "coverage_percent": 2.5,
                         "overlay_path": "/tmp/x_overlay.png",
                         "weight_path": "/weights/KvasirSEG.pth",
                         "preprocessing": "RGB ..."},
    })
    blob = repr(safe)
    for leaked in ("weight_path", "/weights/", "device", "matched_keys",
                   "overlay_path", "/tmp/", "preprocessing", "inference_ms"):
        assert leaked not in blob, leaked
    assert safe["detection"]["count"] == 1
    assert safe["detection"]["detections"][0]["label"] == "lesion"
    assert safe["classification"]["predicted_label"] == "polyps"
    assert safe["segmentation"]["coverage_percent"] == 2.5


def test_sanitize_handles_missing_and_unknown_stages():
    assert _sanitize_evidence({}) == {}
    assert _sanitize_evidence({"detection": None}) == {}
    assert _sanitize_evidence({"unknown": {"count": 1}}) == {}

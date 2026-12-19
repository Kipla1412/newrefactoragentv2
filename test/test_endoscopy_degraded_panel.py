"""Step 8.1 — degraded banner in the evidence panel."""

from __future__ import annotations

from customagents.endoscopy.evidence import (
    DEGRADED_FALSE_NOTE,
    DEGRADED_TRUE_NOTE,
    EvidenceBuilder,
    render_summary,
)


def _panel(degraded=None, set_flag=True):
    builder = EvidenceBuilder(case_id="END-1")
    builder.add("detection", {"inference_status": "ok", "count": 0, "detections": []})
    builder.add("classification", {"inference_status": "ok", "predicted_label": "normal-cecum",
                                   "confidence": 0.7})
    bundle = builder.build()
    if set_flag:
        bundle.degraded = degraded
    return render_summary(bundle)


def test_degraded_true_is_prominent_and_says_incomplete():
    text = _panel(True)
    assert text.startswith(DEGRADED_TRUE_NOTE)
    assert "INCOMPLETE" in text
    assert "partial" in text.lower()


def test_degraded_false_states_all_required_stages_completed():
    text = _panel(False)
    assert text.startswith(DEGRADED_FALSE_NOTE)
    assert "completed" in text.lower()
    assert "INCOMPLETE" not in text


def test_missing_flag_renders_no_banner():
    text = _panel(set_flag=False)
    assert DEGRADED_TRUE_NOTE not in text
    assert DEGRADED_FALSE_NOTE not in text
    assert text.startswith("| Stage |")


def test_none_flag_renders_no_banner():
    text = _panel(None)
    assert DEGRADED_TRUE_NOTE not in text
    assert DEGRADED_FALSE_NOTE not in text


def test_malformed_values_are_not_interpreted():
    for bad in ("yes", 1, 0, [], {}, "true"):
        text = _panel(bad)
        assert DEGRADED_TRUE_NOTE not in text, bad
        assert DEGRADED_FALSE_NOTE not in text, bad


def test_existing_content_is_preserved():
    text = _panel(True)
    assert "| Stage | Status | Observed | Key evidence | Uncertainty |" in text
    assert "**Evidence conflicts**" in text
    assert "No contradictions detected by the configured rules" in text


def test_bundle_serialises_the_flag():
    builder = EvidenceBuilder()
    bundle = builder.build()
    bundle.degraded = True
    assert bundle.to_dict()["degraded"] is True
    assert EvidenceBuilder().build().to_dict()["degraded"] is None

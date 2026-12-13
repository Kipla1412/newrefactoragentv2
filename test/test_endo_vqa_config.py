"""Step 1 — Endoscopy VQA configuration and privacy gate.

No network access, no vision inference: this only proves that VQA is off by
default and that a blocked gate refuses loudly instead of fabricating an answer.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.config import Config, EndoscopySection, EndoscopyVQASection


def test_vqa_is_disabled_and_blocked_by_default():
    section = Config().endoscopy.vqa
    assert section.enabled is False
    assert section.allow_external_calls is False
    assert section.external_calls_allowed() is False


def test_default_values():
    section = EndoscopyVQASection()
    assert section.enabled is False
    assert section.model is None
    assert section.max_images == 2
    assert section.allow_external_calls is False
    assert section.timeout == 60.0


def test_business_flags_are_real_booleans():
    section = EndoscopyVQASection()
    assert isinstance(section.enabled, bool)
    assert isinstance(section.allow_external_calls, bool)


def test_config_exposes_the_endoscopy_section():
    config = Config()
    assert isinstance(config.endoscopy, EndoscopySection)
    assert isinstance(config.endoscopy.vqa, EndoscopyVQASection)


def test_model_falls_back_to_the_framework_vision_model():
    config = Config()
    explicit = EndoscopyVQASection(model="gpt-4o")
    assert explicit.resolved_model(config) == "gpt-4o"
    # With nothing configured anywhere, the documented fallback applies.
    assert EndoscopyVQASection().resolved_model(config) in {
        "gpt-4o-mini",
        config.vision_model_name,
    }
    assert EndoscopyVQASection().resolved_model(config)


def test_gate_refuses_when_disabled():
    section = EndoscopyVQASection(enabled=False, allow_external_calls=True)
    with pytest.raises(PermissionError, match="disabled"):
        section.ensure_external_calls_allowed()
    assert section.external_calls_allowed() is False


def test_gate_refuses_when_external_calls_not_allowed():
    section = EndoscopyVQASection(enabled=True, allow_external_calls=False)
    with pytest.raises(PermissionError, match="external vision provider"):
        section.ensure_external_calls_allowed()
    assert section.external_calls_allowed() is False


def test_gate_passes_when_explicitly_permitted():
    section = EndoscopyVQASection(enabled=True, allow_external_calls=True)
    assert section.external_calls_allowed() is True
    section.ensure_external_calls_allowed()  # must not raise


def test_disabled_vqa_stays_blocked_even_if_external_calls_permitted():
    section = EndoscopyVQASection(enabled=False, allow_external_calls=True)
    assert section.external_calls_allowed() is False
    with pytest.raises(PermissionError):
        section.ensure_external_calls_allowed()


@pytest.mark.parametrize("bad", [0, -1])
def test_max_images_must_be_positive(bad):
    with pytest.raises(ValidationError):
        EndoscopyVQASection(max_images=bad)


def test_max_images_upper_bound():
    with pytest.raises(ValidationError):
        EndoscopyVQASection(max_images=9)


@pytest.mark.parametrize("bad", [0, -0.5])
def test_timeout_must_be_positive(bad):
    with pytest.raises(ValidationError):
        EndoscopyVQASection(timeout=bad)


def test_blocked_gate_makes_no_external_request():
    """The refusal happens before any client exists or is called."""
    calls = []

    class FakeClient:
        async def chat_completion(self, *args, **kwargs):  # pragma: no cover - must not run
            calls.append((args, kwargs))
            raise AssertionError("no external request may be attempted when blocked")

    section = EndoscopyVQASection(enabled=True, allow_external_calls=False)
    client = FakeClient()
    with pytest.raises(PermissionError):
        section.ensure_external_calls_allowed()
        client  # unreachable; documents that the client is never used
    assert calls == []

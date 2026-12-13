"""Step 2 — Endoscopy VQA tool: privacy gate and structured answering.

No network: a fake client records what it was asked and returns canned events.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import types

import pytest
from PIL import Image

from config.config import Config, EndoscopyVQASection
from tools.base import ToolInvocation
from tools.builtin.endo_vqa_tool import EndoVQATool, _parse_answer

GOOD_ANSWER = {
    "observations": ["A well-defined reddish region is visible"],
    "model_evidence": [
        {"source": "endo_segment", "statement": "coverage 11.08% (7263 px)"},
        {"source": "endo_classify", "statement": "class 6 (polyps), confidence 0.62"},
    ],
    "missing": ["segmentation not assessed"],
    "uncertainty": ["No histological confirmation is possible"],
    "evidence_refs": ["endo_segment.coverage_percent", "endo_classify.predicted_label"],
    "answer": "The visible region is consistent with a polypoid lesion.",
}


def _event(text):
    return types.SimpleNamespace(
        type=types.SimpleNamespace(name="MESSAGE_COMPLETE"),
        text_delta=types.SimpleNamespace(content=text),
        error=None,
    )


def _error_event():
    return types.SimpleNamespace(
        type=types.SimpleNamespace(name="ERROR"), text_delta=None, error="quota exceeded"
    )


class FakeClient:
    def __init__(self, payload="", raise_after=None):
        self.payload = payload
        self.calls = []
        self._raise = raise_after

    async def chat_completion(self, messages, model=None, stream=False, **kwargs):
        self.calls.append({"messages": messages, "model": model, "stream": stream, **kwargs})
        if self._raise:
            raise RuntimeError(self._raise)
        if self.payload == "__ERROR_EVENT__":
            yield _error_event()
            return
        yield _event(self.payload)


@pytest.fixture()
def image(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (320, 240), (140, 90, 80)).save(path)
    return path


def _config(enabled=True, allow=True, max_images=2):
    config = Config()
    config.endoscopy.vqa = EndoscopyVQASection(
        enabled=enabled,
        allow_external_calls=allow,
        max_images=max_images,
        model="openai/gpt-4o-mini",
    )
    return config


def _run(tool, image, **params):
    return asyncio.run(tool.execute(ToolInvocation(
        params={"image_path": str(image), "question": "What is visible?", **params},
        cwd=pathlib.Path.cwd(),
    )))


def test_default_config_blocks_and_makes_no_request(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(EndoVQATool(Config(), client=client), image)
    assert result.success is False
    assert result.metadata["vqa_status"] == "blocked"
    assert result.metadata["answer"] is None
    assert client.calls == [], "no provider request may be made while blocked"


def test_disabled_blocks_even_when_allowed(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(EndoVQATool(_config(enabled=False, allow=True), client=client), image)
    assert result.success is False
    assert result.metadata["vqa_status"] == "blocked"
    assert client.calls == []


def test_permitted_call_returns_structured_answer(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(
        EndoVQATool(_config(), client=client),
        image,
        evidence={
            "detection": {"inference_status": "ok", "count": 1},
            "classification": {"inference_status": "ok", "predicted_label": "polyps"},
            "segmentation": {"inference_status": "checkpoint_missing"},
        },
    )
    assert result.success is True
    meta = result.metadata
    assert meta["vqa_status"] == "ok"
    assert meta["answer"] == GOOD_ANSWER["answer"]
    assert meta["model_evidence"][0]["source"] == "endo_segment"
    assert meta["missing"] == ["segmentation not assessed"]
    assert len(client.calls) == 1
    assert client.calls[0]["model"]  # resolved from config, never empty


def test_prompt_separates_sources_and_forbids_diagnosis(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    _run(EndoVQATool(_config(), client=client), image)
    system = client.calls[0]["messages"][0]["content"]
    assert "diagnosis" in system.lower()
    assert "model_evidence" in system
    assert "missing" in system
    assert "uncertainty" in system


def test_original_image_is_attached(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(EndoVQATool(_config(), client=client), image)
    assert result.metadata["images_sent"] == ["original"]
    content = client.calls[0]["messages"][1]["content"]
    assert any(part["type"] == "image_url" for part in content)
    assert content[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_overlay_attached_when_available_and_max_images_respected(image, tmp_path):
    overlay = tmp_path / "overlay.png"
    Image.new("RGB", (256, 256), (200, 0, 0)).save(overlay)
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(
        EndoVQATool(_config(max_images=2), client=client),
        image,
        evidence={"segmentation": {"inference_status": "ok", "overlay_path": str(overlay)}},
    )
    assert result.metadata["images_sent"] == ["original", "segmentation_overlay"]

    client1 = FakeClient(json.dumps(GOOD_ANSWER))
    result1 = _run(
        EndoVQATool(_config(max_images=1), client=client1),
        image,
        evidence={"segmentation": {"inference_status": "ok", "overlay_path": str(overlay)}},
    )
    assert result1.metadata["images_sent"] == ["original"]


def test_unparseable_response_is_an_error_not_an_answer(image):
    client = FakeClient("I cannot comply with that request.")
    result = _run(EndoVQATool(_config(), client=client), image)
    assert result.success is False
    assert result.metadata["vqa_status"] == "unparsed_response"
    assert result.metadata["answer"] is None
    assert "cannot comply" in result.metadata["raw_response"]


def test_provider_error_is_reported(image):
    client = FakeClient("__ERROR_EVENT__")
    result = _run(EndoVQATool(_config(), client=client), image)
    assert result.success is False
    assert result.metadata["vqa_status"] == "failed"
    assert "quota" in (result.metadata["error"] or "")


def test_client_exception_is_reported(image):
    client = FakeClient(raise_after="connection refused")
    result = _run(EndoVQATool(_config(), client=client), image)
    assert result.success is False
    assert result.metadata["vqa_status"] == "failed"


def test_missing_image_after_gate_is_invalid_input(image, tmp_path):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(EndoVQATool(_config(), client=client), tmp_path / "nope.png")
    assert result.success is False
    assert result.metadata["vqa_status"] == "invalid_input"
    assert client.calls == []


def test_parse_answer_tolerates_fences_and_prose():
    fenced = "```json\n" + json.dumps(GOOD_ANSWER) + "\n```"
    assert _parse_answer(fenced)["answer"] == GOOD_ANSWER["answer"]
    prefixed = "Here you go: " + json.dumps(GOOD_ANSWER)
    assert _parse_answer(prefixed)["answer"] == GOOD_ANSWER["answer"]
    assert _parse_answer("no json here") is None


# --------------------------------------------------------------------------- #
# Model resolution and provider pinning
# --------------------------------------------------------------------------- #

from config.config import ModelConfig
from tools.builtin.endo_vqa_tool import resolve_vision_model


def test_logical_registry_name_resolves_through_model_definitions():
    config = Config()
    config.models.definitions["vision"] = ModelConfig(
        provider="openai", name="gpt-4o-mini"
    )
    assert resolve_vision_model(config, "vision") == "openai/gpt-4o-mini"


def test_provider_qualified_name_passes_through():
    config = Config()
    assert resolve_vision_model(config, "openai/gpt-4o") == "openai/gpt-4o"


def test_unresolvable_logical_name_raises_clear_error():
    config = Config()
    with pytest.raises(ValueError, match="neither a provider-qualified LiteLLM id"):
        resolve_vision_model(config, "definitely-not-a-model")


def test_nothing_configured_falls_back_to_openai_mini(monkeypatch):
    monkeypatch.delenv("VISION_MODEL_NAME", raising=False)
    config = Config()
    config.endoscopy.vqa.model = None
    assert resolve_vision_model(config, None) == "openai/gpt-4o-mini"


def test_unresolvable_model_blocks_before_any_request(image, monkeypatch):
    monkeypatch.setenv("VISION_MODEL_NAME", "vision")
    client = FakeClient(json.dumps(GOOD_ANSWER))
    result = _run(EndoVQATool(_config(), client=client), image, model="not-a-real-model")
    assert result.success is False
    assert result.metadata["vqa_status"] == "config_error"
    assert client.calls == []


def test_use_fallbacks_is_disabled_for_vqa(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    _run(EndoVQATool(_config(), client=client), image)
    assert client.calls[0].get("use_fallbacks") is False


def test_vqa_request_is_pinned_to_one_model(image):
    client = FakeClient(json.dumps(GOOD_ANSWER))
    _run(EndoVQATool(_config(), client=client), image)
    call = client.calls[0]
    assert call["model"] and "/" in call["model"], "model must be provider-qualified"
    assert call["use_fallbacks"] is False
    assert len(client.calls) == 1, "a failure must not spawn a second provider call"


def test_framework_api_key_is_forwarded(image, monkeypatch):
    monkeypatch.setenv("API_KEY", "framework-key-123")
    monkeypatch.setenv("BASE_URL", "api.example.com")
    client = FakeClient(json.dumps(GOOD_ANSWER))
    _run(EndoVQATool(_config(), client=client), image)
    call = client.calls[0]
    assert call["api_key"] == "framework-key-123"
    assert call["api_base"] == "https://api.example.com"


def test_no_framework_key_means_no_credentials_override(image, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("BASE_URL", raising=False)
    client = FakeClient(json.dumps(GOOD_ANSWER))
    _run(EndoVQATool(_config(), client=client), image)
    assert "api_key" not in client.calls[0]
    assert "api_base" not in client.calls[0]

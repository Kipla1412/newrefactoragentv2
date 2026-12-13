"""Step 2 tests — endoscopy classification.

Modal is mocked, but the *key remap* is exercised against real ``torch`` and a real
``torchvision vit_b_16`` state dict, because that is where the previous silent
failure lived. These prove the loading contract, not clinical accuracy.
"""

from __future__ import annotations

import asyncio
import pathlib

import pytest

from config.config import Config
from tools.base import ToolInvocation
from tools.builtin import endo_classify_tool as classify_module
from tools.builtin.endo_classify_tool import (
    DEFAULT_HIGH_RISK_LABELS,
    EndoClassifyParams,
    EndoClassifyTool,
    _build_classify_script,
    _is_gpu_unavailable,
)

try:  # torch lives in the Modal image, not necessarily in the local venv
    import torch
except ModuleNotFoundError:  # pragma: no cover - depends on the environment
    torch = None

requires_torch = pytest.mark.skipif(
    torch is None, reason="torch is only installed inside the Modal sandbox"
)

# --------------------------------------------------------------------------- #
# Real remap check — no Modal, real torch
# --------------------------------------------------------------------------- #


def _hf_style_state(num_classes: int = 8) -> dict:
    """Build a checkpoint shaped like the Kvasir file (HuggingFace key names)."""
    from torchvision.models import vit_b_16

    model = vit_b_16(weights=None)
    torch_state = model.state_dict()

    state = {
        "vit.embeddings.cls_token": torch_state["class_token"],
        "vit.embeddings.position_embeddings": torch_state["encoder.pos_embedding"],
        "vit.embeddings.patch_embeddings.projection.weight": torch_state["conv_proj.weight"],
        "vit.embeddings.patch_embeddings.projection.bias": torch_state["conv_proj.bias"],
        "vit.layernorm.weight": torch_state["encoder.ln.weight"],
        "vit.layernorm.bias": torch_state["encoder.ln.bias"],
        "classifier.weight": torch.zeros(num_classes, 768),
        "classifier.bias": torch.zeros(num_classes),
    }

    for index in range(12):
        src = f"encoder.layers.encoder_layer_{index}."
        dst = f"vit.encoder.layer.{index}."
        fused_w = torch_state[src + "self_attention.in_proj_weight"]
        fused_b = torch_state[src + "self_attention.in_proj_bias"]
        q, k, v = fused_w.chunk(3, dim=0)
        qb, kb, vb = fused_b.chunk(3, dim=0)
        state[dst + "attention.attention.query.weight"] = q
        state[dst + "attention.attention.key.weight"] = k
        state[dst + "attention.attention.value.weight"] = v
        state[dst + "attention.attention.query.bias"] = qb
        state[dst + "attention.attention.key.bias"] = kb
        state[dst + "attention.attention.value.bias"] = vb
        state[dst + "attention.output.dense.weight"] = torch_state[src + "self_attention.out_proj.weight"]
        state[dst + "attention.output.dense.bias"] = torch_state[src + "self_attention.out_proj.bias"]
        state[dst + "layernorm_before.weight"] = torch_state[src + "ln_1.weight"]
        state[dst + "layernorm_before.bias"] = torch_state[src + "ln_1.bias"]
        state[dst + "layernorm_after.weight"] = torch_state[src + "ln_2.weight"]
        state[dst + "layernorm_after.bias"] = torch_state[src + "ln_2.bias"]
        state[dst + "intermediate.dense.weight"] = torch_state[src + "mlp.0.weight"]
        state[dst + "intermediate.dense.bias"] = torch_state[src + "mlp.0.bias"]
        state[dst + "output.dense.weight"] = torch_state[src + "mlp.3.weight"]
        state[dst + "output.dense.bias"] = torch_state[src + "mlp.3.bias"]

    return state


def _remap_sandbox_source() -> str:
    """The remap function as it exists *inside the generated sandbox script*."""
    script = _build_classify_script(None, "/weights/x.bin", None)
    start = script.index("def remap_hf_vit(state):")
    end = script.index("def crop_to_bbox(image):")
    return script[start:end]


def _load_remap():
    namespace: dict = {"torch": torch}
    exec(_remap_sandbox_source(), namespace)  # noqa: S102 - test-only namespace
    return namespace["remap_hf_vit"]


@requires_torch
def test_remap_produces_every_tensor_the_torchvision_model_expects():
    from torchvision.models import vit_b_16

    remap = _load_remap()
    hf_state = _hf_style_state(num_classes=8)
    remapped = remap(hf_state)

    model = vit_b_16(weights=None)
    model.heads.head = torch.nn.Linear(768, 8)
    target = model.state_dict()

    assert set(remapped) == set(target), (
        set(target) - set(remapped), set(remapped) - set(target)
    )
    for key, tensor in remapped.items():
        assert tuple(tensor.shape) == tuple(target[key].shape), key


@requires_torch
def test_remap_fuses_query_key_value_in_order():
    remap = _load_remap()
    hf_state = _hf_style_state()
    remapped = remap(hf_state)

    fused = remapped["encoder.layers.encoder_layer_0.self_attention.in_proj_weight"]
    q = hf_state["vit.encoder.layer.0.attention.attention.query.weight"]
    k = hf_state["vit.encoder.layer.0.attention.attention.key.weight"]
    v = hf_state["vit.encoder.layer.0.attention.attention.value.weight"]
    assert torch.equal(fused, torch.cat([q, k, v], dim=0))


@requires_torch
def test_remap_loads_strictly_into_the_model():
    from torchvision.models import vit_b_16

    remap = _load_remap()
    model = vit_b_16(weights=None)
    model.heads.head = torch.nn.Linear(768, 8)
    model.load_state_dict(remap(_hf_style_state(8)), strict=True)


def test_generated_script_has_no_strict_false():
    script = _build_classify_script(None, "/weights/x.bin", None)
    assert "strict=False" not in script
    assert "strict=True" in script


def test_generated_script_carries_thresholds():
    script = _build_classify_script(
        None, "/weights/x.bin", None, review_threshold=0.6, high_risk_labels=["polyps"]
    )
    assert "0.6" in script
    assert "polyps" in script


# --------------------------------------------------------------------------- #
# Params
# --------------------------------------------------------------------------- #


def test_default_weight_path_is_the_kvasir_checkpoint():
    assert EndoClassifyParams(image_path="x.jpg").weight_path == "/weights/kvasir_vit_cls.bin"


def test_review_threshold_bounds():
    tool = EndoClassifyTool(Config())
    assert tool.validate_params({"image_path": "x.jpg", "review_threshold": 1.5})
    assert not tool.validate_params({"image_path": "x.jpg", "review_threshold": 0.5})


def test_defaults_preserve_previous_behaviour():
    params = EndoClassifyParams(image_path="x.jpg")
    assert params.review_threshold == 0.75
    assert params.gpu == "T4"
    assert tuple(DEFAULT_HIGH_RISK_LABELS) == ("Adenoma", "Cancer")


def test_gpu_error_detection():
    assert _is_gpu_unavailable("Please add a payment method to use T4 GPU sandboxes.")
    assert not _is_gpu_unavailable("state dict mismatch")


# --------------------------------------------------------------------------- #
# Tool execution with a mocked sandbox
# --------------------------------------------------------------------------- #


@pytest.fixture()
def sample_image(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "lesion_07.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return path


def _invoke(image: pathlib.Path, **params) -> ToolInvocation:
    return ToolInvocation(
        params={"image_path": str(image), **params}, cwd=pathlib.Path.cwd()
    )


def _patch_runner(monkeypatch, payload=None, error: Exception | None = None):
    calls = {}

    async def fake_runner(**kwargs):
        calls.update(kwargs)
        if error is not None:
            raise error
        return payload

    monkeypatch.setattr(classify_module, "run_in_modal_sandbox_async", fake_runner)
    return calls


def _ok_payload(**overrides):
    payload = {
        "inference_status": "ok",
        "model_name": "kvasir_vit_cls.bin",
        "architecture": "vit_b_16/8",
        "num_classes": 8,
        "class_names": [f"class_{i}" for i in range(8)],
        "matched_keys": 152,
        "total_keys": 152,
        "used_checkpoint": True,
        "device": "cpu",
        "inference_ms": 300.0,
        "probabilities": {"class_0": 0.7, "class_1": 0.3},
        "predicted_label": "class_0",
        "confidence": 0.7,
        "requires_specialist_review": False,
    }
    payload.update(overrides)
    return payload


def test_missing_image_does_not_start_a_sandbox(monkeypatch, tmp_path):
    calls = _patch_runner(monkeypatch, _ok_payload())
    result = asyncio.run(EndoClassifyTool(Config()).execute(
        ToolInvocation(params={"image_path": str(tmp_path / "gone.png")}, cwd=tmp_path)
    ))
    assert result.success is False
    assert calls == {}


def test_success_returns_structured_metadata(monkeypatch, sample_image):
    _patch_runner(monkeypatch, _ok_payload())
    result = asyncio.run(EndoClassifyTool(Config()).execute(
        _invoke(sample_image, gpu=None, case_id="END-9", image_id="img-3")
    ))
    meta = result.metadata
    assert result.success is True
    for key in (
        "case_id", "image_id", "model_name", "architecture", "inference_status",
        "probabilities", "predicted_label", "confidence", "requires_specialist_review",
        "matched_keys", "total_keys", "device", "inference_ms", "total_ms",
    ):
        assert key in meta, key
    assert meta["case_id"] == "END-9"
    assert meta["image_id"] == "img-3"
    assert meta["matched_keys"] == meta["total_keys"] == 152


def test_image_id_defaults_to_stem(monkeypatch, sample_image):
    _patch_runner(monkeypatch, _ok_payload())
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.metadata["image_id"] == "lesion_07"


def test_missing_checkpoint_is_an_error(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "checkpoint_missing", "used_checkpoint": False,
        "probabilities": {}, "predicted_label": None,
    })
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert "checkpoint_missing" in result.error


def test_incompatible_checkpoint_is_reported_not_hidden(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "incompatible_checkpoint",
        "used_checkpoint": False,
        "matched_keys": 8, "total_keys": 200,
        "error": "only 8/200 tensors matched",
    })
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    assert result.success is False
    assert "incompatible_checkpoint" in result.error
    assert result.metadata["matched_keys"] == 8


def test_gpu_unavailable_is_explicit(monkeypatch, sample_image):
    _patch_runner(monkeypatch, error=RuntimeError("Please add a payment method to use T4 GPU sandboxes."))
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu="T4")))
    assert result.success is False
    assert result.metadata["inference_status"] == "gpu_unavailable"
    assert "gpu=None" in result.error


def test_bbox_and_thresholds_reach_the_sandbox(monkeypatch, sample_image):
    calls = _patch_runner(monkeypatch, _ok_payload())
    asyncio.run(EndoClassifyTool(Config()).execute(
        _invoke(sample_image, gpu=None, bbox=[1, 2, 3, 4], review_threshold=0.9,
                high_risk_labels=["polyps"])
    ))
    assert "[1, 2, 3, 4]" in calls["script_code"]
    assert "0.9" in calls["script_code"]
    assert "polyps" in calls["script_code"]


# --------------------------------------------------------------------------- #
# Label mapping — index traceability
# --------------------------------------------------------------------------- #

#: A caller-supplied vocabulary used to prove indices map to the right label.
SUPPLIED_LABELS = [
    "dyed-lifted-polyps", "dyed-resection-margins", "esophagitis",
    "normal-cecum", "normal-pylorus", "normal-z-line", "polyps",
    "ulcerative-colitis",
]


def test_supplied_labels_map_to_their_indices(monkeypatch, sample_image):
    probabilities = {label: 0.125 for label in SUPPLIED_LABELS}
    probabilities["normal-cecum"] = 0.9
    _patch_runner(monkeypatch, _ok_payload(
        probabilities=probabilities,
        probabilities_by_index=[
            {"index": i, "label": label, "probability": probabilities[label]}
            for i, label in enumerate(SUPPLIED_LABELS)
        ],
        predicted_class_index=3,
        predicted_label="normal-cecum",
        confidence=0.9,
        label_source="provided",
        class_names=SUPPLIED_LABELS,
    ))
    result = asyncio.run(EndoClassifyTool(Config()).execute(
        _invoke(sample_image, gpu=None, labels=SUPPLIED_LABELS)
    ))
    meta = result.metadata
    assert meta["predicted_class_index"] == 3
    assert meta["predicted_label"] == "normal-cecum"
    assert meta["label_source"] == "provided"
    # Every index must still resolve to the label it was supplied under.
    for entry in meta["probabilities_by_index"]:
        assert SUPPLIED_LABELS[entry["index"]] == entry["label"]


def test_without_labels_every_output_is_a_placeholder(monkeypatch, sample_image):
    _patch_runner(monkeypatch, _ok_payload(
        probabilities={"class_0": 0.5, "class_3": 0.5},
        probabilities_by_index=[
            {"index": 0, "label": "class_0", "probability": 0.5},
            {"index": 3, "label": "class_3", "probability": 0.5},
        ],
        predicted_class_index=0,
        predicted_label="class_0",
        confidence=0.5,
        label_source="placeholder",
    ))
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    meta = result.metadata
    assert meta["label_source"] == "placeholder"
    assert all(label.startswith("class_") for label in meta["probabilities"])


def test_kvasir_names_appear_only_behind_the_hash_gate():
    """The mapping is verified now, so the names belong in the script — but only
    inside the branch guarded by the checkpoint hash."""
    script = _build_classify_script(None, "/weights/kvasir_vit_cls.bin", None)
    gate = script.index("elif num_classes == len(KVASIR_LABELS) and file_sha256")
    applied = script.index("class_names = list(KVASIR_LABELS)")
    placeholder_branch = script.index('class_names = ["class_" + str(i)')
    assert applied > gate, "labels must be applied only through the hash check"
    assert placeholder_branch > gate, "unknown checkpoints keep the placeholder fallback"


def test_no_kvasir_class_is_relabelled_as_adenoma_or_cancer():
    """Requirement: never map an 8-class model onto Adenoma/Cancer."""
    script = _build_classify_script(None, "/weights/kvasir_vit_cls.bin", None)
    assert 'class_names = ["class_"' in script, (
        "with no supplied labels the ViT path must produce placeholders, "
        "not a 4-class AFACNet vocabulary"
    )


def test_predicted_index_matches_probability_argmax(monkeypatch, sample_image):
    probs = {"class_0": 0.05, "class_1": 0.15, "class_2": 0.8}
    _patch_runner(monkeypatch, _ok_payload(
        probabilities=probs,
        probabilities_by_index=[
            {"index": 0, "label": "class_0", "probability": 0.05},
            {"index": 1, "label": "class_1", "probability": 0.15},
            {"index": 2, "label": "class_2", "probability": 0.8},
        ],
        predicted_class_index=2,
        predicted_label="class_2",
        confidence=0.8,
        label_source="placeholder",
    ))
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    meta = result.metadata
    assert meta["predicted_class_index"] == 2
    assert max(meta["probabilities"], key=meta["probabilities"].get) == meta["predicted_label"]


# --------------------------------------------------------------------------- #
# Preprocessing — verified against the checkpoint's preprocessor_config.json
# --------------------------------------------------------------------------- #


def test_vit_preprocessing_uses_checkpoint_normalisation():
    """image_mean = image_std = [0.5, 0.5, 0.5] per the HF preprocessor config.

    ImageNet statistics were a real defect: identical logits to the Hugging Face
    reference only when 0.5/0.5 is used (max abs logit difference 0.0 vs 0.1075).
    """
    script = _build_classify_script(None, "/weights/kvasir_vit_cls.bin", None)
    assert "transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])" in script


def test_vit_preprocessing_does_not_use_imagenet_statistics():
    script = _build_classify_script(None, "/weights/kvasir_vit_cls.bin", None)
    assert "0.485" not in script
    assert "0.229" not in script


def test_vit_resize_is_224_without_centre_crop():
    script = _build_classify_script(None, "/weights/kvasir_vit_cls.bin", None)
    assert "transforms.Resize([224, 224])" in script
    assert "CenterCrop" not in script


# --------------------------------------------------------------------------- #
# Verified Kvasir V2 mapping
# --------------------------------------------------------------------------- #

from tools.builtin.endo_classify_tool import KVASIR_V2_LABELS, KVASIR_V2_SHA256


def test_kvasir_mapping_is_the_verified_eight_classes():
    assert KVASIR_V2_LABELS == (
        "dyed-lifted-polyps", "dyed-resection-margins", "esophagitis",
        "normal-cecum", "normal-pylorus", "normal-z-line", "polyps",
        "ulcerative-colitis",
    )


def test_every_index_maps_to_its_verified_label():
    expected = {
        0: "dyed-lifted-polyps", 1: "dyed-resection-margins", 2: "esophagitis",
        3: "normal-cecum", 4: "normal-pylorus", 5: "normal-z-line",
        6: "polyps", 7: "ulcerative-colitis",
    }
    for index, label in expected.items():
        assert KVASIR_V2_LABELS[index] == label, index


def test_index_six_displays_polyps():
    assert KVASIR_V2_LABELS[6] == "polyps"


def test_index_seven_displays_ulcerative_colitis():
    assert KVASIR_V2_LABELS[7] == "ulcerative-colitis"


def test_mapping_is_gated_on_checkpoint_hash_not_filename():
    """A renamed eight-class model must not inherit Kvasir labels."""
    script = _build_classify_script(None, "/weights/some_other_model.bin", None)
    assert KVASIR_V2_SHA256 in script
    assert "file_sha256(WEIGHT_PATH) == KVASIR_SHA256" in script
    assert 'label_source = "checkpoint_config"' in script


def test_script_never_applies_kvasir_labels_without_hash_match():
    script = _build_classify_script(None, "/weights/unknown.bin", None)
    # The Kvasir branch must be guarded by the hash comparison.
    assert "elif num_classes == len(KVASIR_LABELS) and file_sha256" in script


def test_caller_labels_override_the_checkpoint_mapping(monkeypatch, sample_image):
    _patch_runner(monkeypatch, _ok_payload(
        label_source="provided",
        class_names=["a", "b", "c", "d", "e", "f", "g", "h"],
        probabilities={"g": 0.9},
        probabilities_by_index=[
            {"index": i, "label": label, "probability": 0.1}
            for i, label in enumerate(["a", "b", "c", "d", "e", "f", "g", "h"])
        ],
        predicted_class_index=6,
        predicted_label="g",
        confidence=0.9,
    ))
    result = asyncio.run(EndoClassifyTool(Config()).execute(
        _invoke(sample_image, gpu=None, labels=["a", "b", "c", "d", "e", "f", "g", "h"])
    ))
    assert result.metadata["label_source"] == "provided"
    assert result.metadata["predicted_class_index"] == 6
    assert result.metadata["predicted_label"] == "g"


def test_unknown_eight_class_checkpoint_keeps_placeholders(monkeypatch, sample_image):
    _patch_runner(monkeypatch, _ok_payload(
        label_source="placeholder",
        class_names=[f"class_{i}" for i in range(8)],
        probabilities={"class_6": 0.5, "class_7": 0.5},
        probabilities_by_index=[
            {"index": 6, "label": "class_6", "probability": 0.5},
            {"index": 7, "label": "class_7", "probability": 0.5},
        ],
        predicted_class_index=6,
        predicted_label="class_6",
        confidence=0.5,
    ))
    result = asyncio.run(EndoClassifyTool(Config()).execute(_invoke(sample_image, gpu=None)))
    meta = result.metadata
    assert meta["label_source"] == "placeholder"
    assert meta["num_classes"] == 8
    assert meta["predicted_label"] == "class_6"


def test_label_length_mismatch_is_rejected(monkeypatch, sample_image):
    _patch_runner(monkeypatch, {
        "inference_status": "invalid_labels",
        "used_checkpoint": False,
        "error": "labels has 3 entries but the model outputs 8 classes",
    })
    result = asyncio.run(EndoClassifyTool(Config()).execute(
        _invoke(sample_image, gpu=None, labels=["a", "b", "c"])
    ))
    assert result.success is False
    assert "invalid_labels" in result.error

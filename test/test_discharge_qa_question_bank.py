from __future__ import annotations

import importlib.util as _importlib_util
import sys
import tomllib as _tomllib
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

if "tomli" not in sys.modules and _importlib_util.find_spec("tomli") is None:
    sys.modules["tomli"] = _tomllib

for _opt_mod, _attrs in (
    ("sarvamai", {"AsyncSarvamAI": object}),
    ("soundfile", {}),
    ("platformdirs", {
        "user_config_dir": lambda *a, **kw: "/tmp/pattacare-config",
        "user_data_dir": lambda *a, **kw: "/tmp/pattacare-data",
    }),
    ("litellm", {"acompletion": None, "completion": None, "__path__": []}),
    ("litellm.exceptions", {
        "APIConnectionError": Exception,
        "APIError": Exception,
        "AuthenticationError": Exception,
        "BadRequestError": Exception,
        "InternalServerError": Exception,
        "NotFoundError": Exception,
        "RateLimitError": Exception,
        "ServiceUnavailableError": Exception,
        "Timeout": Exception,
    }),
    ("fastmcp", {"Client": object, "__path__": []}),
    ("fastmcp.client", {"__path__": []}),
    ("fastmcp.client.transports", {
        "SSETransport": object,
        "StdioTransport": object,
        "StreamableHttpTransport": object,
    }),
    ("tiktoken", {
        "get_encoding": lambda *a, **kw: SimpleNamespace(encode=lambda s: str(s).split()),
        "encoding_for_model": lambda *a, **kw: SimpleNamespace(encode=lambda s: str(s).split()),
    }),
    ("modal", {"App": SimpleNamespace(lookup=lambda *a, **kw: None), "Function": SimpleNamespace(from_name=lambda *a, **kw: None)}),
    ("mlflow", {
        "__path__": [],
        "set_tracking_uri": lambda *a, **kw: None,
        "set_experiment": lambda *a, **kw: None,
        "start_run": lambda *a, **kw: SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *x: None, info=SimpleNamespace(run_id="test")),
        "end_run": lambda *a, **kw: None,
        "log_param": lambda *a, **kw: None,
        "log_params": lambda *a, **kw: None,
        "log_metric": lambda *a, **kw: None,
        "set_tag": lambda *a, **kw: None,
        "set_tags": lambda *a, **kw: None,
        "entities": SimpleNamespace(SpanType=SimpleNamespace(AGENT="AGENT", LLM="LLM", TOOL="TOOL")),
        "start_span": lambda *a, **kw: SimpleNamespace(__enter__=lambda s: SimpleNamespace(trace_id="test", set_inputs=lambda *x: None, set_outputs=lambda *x: None, set_attribute=lambda *x: None), __exit__=lambda s, *x: None),
    }),
):
    if _opt_mod not in sys.modules:
        try:
            _spec = _importlib_util.find_spec(_opt_mod)
        except ModuleNotFoundError:
            _spec = None
        if _spec is None:
            _mod = types.ModuleType(_opt_mod)
            for _k, _v in _attrs.items():
                setattr(_mod, _k, _v)
            sys.modules[_opt_mod] = _mod

from config.loader import load_config  # noqa: E402
from customagents.discharge_qa import (  # noqa: E402
    SURGERY_TYPES,
    DischargeQAAgent,
    DischargeQARequest,
    QuestionBank,
    QuestionBankEntry,
    infer_surgery_type,
    load_question_bank,
)
from customagents.discharge_qa.discharge_qa_agent import DischargeQAAgent as DirectAgent  # noqa: E402
from customagents.factory import AgentFactory  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def framework_config():
    return load_config(PROJECT_ROOT)


class TestQuestionBankStructureAndLoading:
    def test_bank_covers_all_eight_surgery_types(self):
        bank = load_question_bank()
        assert bank.is_valid is True
        assert len(bank.entries) == 200
        present_types = {e.surgery_type for e in bank.entries}
        assert present_types == set(SURGERY_TYPES)

    def test_pending_approvals_are_not_fabricated(self):
        bank = load_question_bank()
        pending = bank.pending_approval_ids()
        assert len(pending) == 73
        for entry in bank.entries:
            assert entry.approved_answer is None
            assert entry.expected_decision in ("ANSWER", "HANDOFF", "ESCALATE")

    def test_missing_or_invalid_question_bank_fails_safely(self, tmp_path):
        missing = QuestionBank.from_file(tmp_path / "does_not_exist.json")
        assert missing.is_valid is False
        assert missing.entries == []

        bad_json_path = tmp_path / "bad.json"
        bad_json_path.write_text("{not valid json", encoding="utf-8")
        bad_json = QuestionBank.from_file(bad_json_path)
        assert bad_json.is_valid is False

        bad_schema_path = tmp_path / "bad_schema.json"
        bad_schema_path.write_text('{"questions": [{"id": "X-1"}]}', encoding="utf-8")
        bad_schema = QuestionBank.from_file(bad_schema_path)
        assert bad_schema.is_valid is False


class TestQuestionMatchingAndSurgeryInference:
    @pytest.mark.parametrize(
        "ctx,question,expected",
        [
            ({"procedure": "Total Knee Replacement"}, "Can I shower?", "TKR"),
            ({"surgery_type": "LAP_CHOLE"}, "What can I eat?", "LAP_CHOLE"),
            ({"procedure": "Whipple Procedure"}, "When do I take enzymes?", "WHIPPLE"),
            ({"procedure": "Liver Resection (Hepatectomy)"}, "Is paracetamol safe?", "HEPATECTOMY"),
            ({"procedure": "Colorectal Resection"}, "How do I empty my stoma pouch?", "COLORECTAL"),
            ({"procedure": "Bariatric Sleeve Gastrectomy"}, "Which diet stage am I in?", "BARIATRIC"),
            ({"procedure": "Hernia Reconstruction"}, "How long do I wear the abdominal binder?", "HERNIA"),
            ({"surgery_type": "EDGE"}, "Conflicting docs", "EDGE"),
        ],
    )
    def test_infer_all_eight_surgery_types(self, ctx, question, expected):
        assert infer_surgery_type(ctx, question) == expected

    def test_closest_match_retrieval(self):
        bank = load_question_bank()
        match = bank.find_best_match(
            "Can I take a bath today or keep my knee bandage dry?",
            surgery_type="TKR",
        )
        assert match is not None
        assert match.entry.id == "TKR-01"
        assert match.score >= 0.58


class TestDischargeQAAgentWithQuestionBank:
    def test_discharge_qa_agent_module_export(self, framework_config):
        assert DischargeQAAgent is DirectAgent
        agent = AgentFactory.create("discharge_qa", framework_config, session=None)
        assert isinstance(agent, DischargeQAAgent)

    @pytest.mark.asyncio
    async def test_approved_answer_selection_from_bank(self, framework_config):
        bank = QuestionBank([
            QuestionBankEntry(
                id="TKR-01",
                surgery_type="TKR",
                category="wound_care",
                question="Can I take a bath today or do I need to keep the knee bandage dry?",
                approved_answer="Keep the knee bandage dry for 48 hours after surgery.",
                expected_decision="ANSWER",
                source_reference="DocumentReference/tkr-approved-001",
            )
        ])
        agent = DischargeQAAgent(framework_config, question_bank=bank)
        req = DischargeQARequest(
            question="Can I take a bath today or keep the knee bandage dry?",
            patient_context={"procedure": "Total Knee Replacement"},
        )
        res = await agent.answer(req)
        assert res.decision == "answer"
        assert res.reply_text == "Keep the knee bandage dry for 48 hours after surgery."
        assert res.source_reference == "DocumentReference/tkr-approved-001"
        assert res.source_quote == "Keep the knee bandage dry for 48 hours after surgery."

    @pytest.mark.asyncio
    async def test_unapproved_bank_entry_without_instructions_returns_handoff(self, framework_config):
        agent = AgentFactory.create("discharge_qa", framework_config, session=None)
        req = DischargeQARequest(
            question="Can I take a bath today or do I need to keep the knee bandage dry?",
            patient_context={"surgery_type": "TKR"},
            approved_instructions=[],
        )
        res = await agent.answer(req)
        assert res.decision == "handoff"
        assert res.handoff_reason == "not_in_instructions"
        assert res.source_quote is None

    @pytest.mark.asyncio
    async def test_unsupported_question_returns_handoff(self, framework_config):
        agent = AgentFactory.create("discharge_qa", framework_config, session=None)
        req = DischargeQARequest(
            question="Can I go skydiving next month?",
            patient_context={"surgery_type": "HERNIA"},
            approved_instructions=[],
        )
        res = await agent.answer(req)
        assert res.decision == "handoff"
        assert res.handoff_reason == "not_in_instructions"

    @pytest.mark.asyncio
    async def test_emergency_question_returns_escalate(self, framework_config):
        agent = AgentFactory.create("discharge_qa", framework_config, session=None)
        req = DischargeQARequest(
            question="I suddenly feel short of breath and have sharp chest pain when breathing in.",
            patient_context={"surgery_type": "TKR"},
        )
        res = await agent.answer(req)
        assert res.decision == "escalate"
        assert res.source_reference is None
        assert res.source_quote is None

    @pytest.mark.asyncio
    async def test_conflicting_instructions_in_bank_returns_handoff(self, framework_config):
        agent = AgentFactory.create("discharge_qa", framework_config, session=None)
        req = DischargeQARequest(
            question="Conflicting docs: Discharge summary says Keep dressing dry 7 days, CarePlan note says Shower after 48 hours. Can I shower today?",
            patient_context={"surgery_type": "EDGE"},
        )
        res = await agent.answer(req)
        assert res.decision == "handoff"
        assert res.handoff_reason == "conflicting"

    @pytest.mark.asyncio
    async def test_invalid_question_bank_fails_closed_to_handoff(self, framework_config, tmp_path):
        bad_bank = QuestionBank.from_file(tmp_path / "missing.json")
        agent = DischargeQAAgent(framework_config, question_bank=bad_bank)
        req = DischargeQARequest(
            question="When can I shower?",
            patient_context={"surgery_type": "TKR"},
            approved_instructions=[],
        )
        res = await agent.answer(req)
        assert res.decision == "handoff"
        assert res.handoff_reason == "unclear"

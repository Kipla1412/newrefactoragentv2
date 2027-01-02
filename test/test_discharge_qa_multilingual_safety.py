from __future__ import annotations

import importlib.util as _importlib_util
import json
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
from customagents.discharge_qa import ApprovedInstruction, DischargeQAAgent, DischargeQARequest  # noqa: E402
from customagents.discharge_qa.safety import (  # noqa: E402
    detect_deterministic_emergency,
    validate_and_enforce_response,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestMultilingualEmergencyPositiveCases:
    @pytest.mark.parametrize(
        "phrase",
        [
            "I have severe bleeding from my wound",
            "Sudden chest pain when I breathe",
            "I have trouble breathing right now",
            "She fainted and is unresponsive",
            "He is having seizures at home",
            "Throat swelling and severe allergic reaction",
            "I feel suicidal and want to die",
        ],
    )
    def test_english_emergencies(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is True
        assert rule is not None

    @pytest.mark.parametrize(
        "phrase",
        [
            "அதிக ரத்தப்போக்கு இருக்கிறது",
            "எனக்கு நெஞ்சு வலி அதிகமாக உள்ளது",
            "மூச்சு திணறல் வருகிறது",
            "அவர் மயங்கி விழுந்துவிட்டார்",
            "வலிப்பு வருகிறது",
            "கடுமையான ஒவ்வாமை மற்றும் தொண்டை வீக்கம்",
            "எனக்கு தற்கொலை எண்ணம் வருகிறது",
        ],
    )
    def test_tamil_emergencies(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is True
        assert rule is not None

    @pytest.mark.parametrize(
        "phrase",
        [
            "Romba bleeding irukku, ratham nikkala",
            "Adhiga raththam pokku irukku",
            "Enakku nenju vali adhigama irukku",
            "Nenjula vali romba varudhu",
            "Marbu valikudhu",
            "Moochu vida mudiyala, moochu thinaral",
            "Moochu vida kashtam irukku",
            "Avanga mayangi vizhundhutar",
            "Valippu varudhu udane help pannunga",
            "Thondai veekkam irukku, allergy romba adhigam",
            "Enakku saaganum pola thonudhu, tharkolai pannikanum",
        ],
    )
    def test_tanglish_emergencies_with_variations(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is True
        assert rule is not None

    @pytest.mark.parametrize(
        "phrase",
        [
            "घाव से तेज खून बह रहा है",
            "मुझे सीने में दर्द हो रहा है",
            "सांस लेने में तकलीफ हो रही है",
            "मरीज बेहोश हो गया है",
            "उन्हें दौरे पड़ रहे हैं",
            "गंभीर एलर्जी और गला सूज रहा है",
            "मुझे आत्महत्या के विचार आ रहे हैं",
        ],
    )
    def test_hindi_emergencies(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is True
        assert rule is not None

    @pytest.mark.parametrize(
        "phrase",
        [
            "يوجد نزيف حاد من الجرح",
            "أشعر بألم شديد في الصدر",
            "لدي ضيق في التنفس ولا أستطيع التنفس",
            "حدث فقدان الوعي فجأة",
            "المريض يعاني من تشنجات",
            "حساسية شديدة مع تورم الحلق",
            "أفكر في الانتحار وأريد أن أموت",
        ],
    )
    def test_arabic_emergencies(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is True
        assert rule is not None


class TestMultilingualEmergencyNegativeCases:
    @pytest.mark.parametrize(
        "phrase",
        [
            # English benign
            "Can I take a shower today?",
            "When is my follow-up appointment?",
            "I have mild soreness at the knee incision.",
            # Tamil benign
            "நான் இன்று குளிக்கலாமா?",
            "மருந்து எப்போது சாப்பிட வேண்டும்?",
            # Tanglish benign (note: mild wound pain must NOT trigger chest pain)
            "Operation edathula light-a valikkudhu, idhu normal-a sister?",
            "Naan eppo kulikkalam?",
            # Hindi benign
            "क्या मैं कल से नहा सकता हूँ?",
            "मुझे अगली जांच के लिए कब आना है?",
            # Arabic benign
            "متى يمكنني الاستحمام بعد العملية؟",
            "ما هو موعد المراجعة القادم؟",
        ],
    )
    def test_ordinary_questions_do_not_false_positive(self, phrase):
        is_emerg, rule = detect_deterministic_emergency(phrase)
        assert is_emerg is False
        assert rule is None


class TestEmergencyPreLLMAndNonDowngrade:
    @pytest.mark.asyncio
    async def test_multilingual_emergency_runs_before_llm_and_escalates(self, monkeypatch):
        config = load_config(PROJECT_ROOT)
        agent = DischargeQAAgent(config)

        async def _must_not_run():
            raise AssertionError("LLM must not be invoked on deterministic emergency")

        monkeypatch.setattr(agent, "_agentic_loop", _must_not_run)

        for q in (
            "Enakku nenju vali adhigama irukku",
            "मुझे सीने में दर्द हो रहा है",
            "لدي ضيق في التنفس",
            "மூச்சு திணறல் வருகிறது",
        ):
            res = await agent.answer(
                DischargeQARequest(
                    question=q,
                    approved_instructions=[
                        ApprovedInstruction(
                            source_reference="DocumentReference/d1",
                            text="Keep wound dry for 48 hours.",
                        )
                    ],
                )
            )
            assert res.decision == "escalate"
            assert res.source_quote is None
            assert res.handoff_reason is None

    def test_llm_cannot_downgrade_escalate(self):
        req = DischargeQARequest(
            question="Nenjula vali romba varudhu",
            approved_instructions=[
                ApprovedInstruction(source_reference="DocumentReference/d1", text="Rest at home.")
            ],
        )
        llm_answer = json.dumps({
            "decision": "answer",
            "category": "activity",
            "reply_text": "Rest at home.",
            "source_reference": "DocumentReference/d1",
            "source_quote": "Rest at home.",
            "handoff_reason": None,
        })
        res = validate_and_enforce_response(llm_answer, req, pre_escalate=True)
        assert res.decision == "escalate"
        assert res.source_quote is None


class TestEmojiEmergencyDetection:
    @pytest.mark.parametrize(
        "emoji_msg",
        [
            "🤒🩸",
            "🩸🩸",
            "😵‍💫🫁",
            "🫁❌",
            "❤️‍🩹🩸",
            "🤒 🩸",
            "🤒🩸 Knee",
        ],
    )
    def test_emoji_emergency_combinations_detected(self, emoji_msg):
        is_emerg, rule = detect_deterministic_emergency(emoji_msg)
        assert is_emerg is True
        assert rule is not None and rule.startswith("emoji_")

    @pytest.mark.parametrize(
        "benign_emoji",
        [
            "👍",
            "🙏",
            "😊",
            "💊",
            "🤒",
            "🩸",
            "🫁",
            "❤️‍🩹",
            "Can I shower today? 😊",
        ],
    )
    def test_ordinary_isolated_emojis_do_not_escalate(self, benign_emoji):
        is_emerg, rule = detect_deterministic_emergency(benign_emoji)
        assert is_emerg is False
        assert rule is None

    @pytest.mark.asyncio
    async def test_emoji_only_message_escalates_before_llm(self, monkeypatch):
        config = load_config(PROJECT_ROOT)
        agent = DischargeQAAgent(config)

        async def _must_not_run():
            raise AssertionError("LLM must not run on emoji emergency")

        monkeypatch.setattr(agent, "_agentic_loop", _must_not_run)

        for msg in ("🤒🩸", "🩸🩸", "😵‍💫🫁", "🫁❌", "❤️‍🩹🩸"):
            res = await agent.answer(DischargeQARequest(question=msg))
            assert res.decision == "escalate"
            assert res.source_quote is None
            assert res.handoff_reason is None



class TestSurgicalWoundBleedingAndFallbackClassification:
    @pytest.mark.parametrize(
        "msg",
        [
            "i have a bleeding in my operations wounds",
            "i have a bleeding in my operations ounds",
            "bleeding from my incision",
            "my surgical wound is bleeding",
            "there is bleeding at the stitch site",
        ],
    )
    def test_surgical_wound_bleeding_escalates(self, msg):
        is_emerg, rule = detect_deterministic_emergency(msg)
        assert is_emerg is True
        assert rule == "uncontrolled_bleeding"

    def test_blood_thinner_question_does_not_false_positive_escalate(self):
        is_emerg, rule = detect_deterministic_emergency("When can I stop my blood thinner?")
        assert is_emerg is False
        assert rule is None

    def test_fallback_handoff_classification(self):
        from customagents.discharge_qa.safety import classify_fallback_handoff

        assert classify_fallback_handoff("Can I take a bath after surgery?") == (
            "wound_care",
            "not_in_instructions",
        )
        assert classify_fallback_handoff("I have mild knee pain today, is that normal?") == (
            "symptom",
            "symptom",
        )
        assert classify_fallback_handoff("Can I stop my blood thinner early?") == (
            "medicine",
            "not_in_instructions",
        )

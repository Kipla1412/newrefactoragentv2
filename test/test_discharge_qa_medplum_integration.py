from __future__ import annotations

import base64
import importlib.util as _importlib_util
import json
import sys
import tomllib as _tomllib
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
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

from agent.events import AgentEventType  # noqa: E402
from config.loader import load_config  # noqa: E402
from customagents.discharge_qa import (  # noqa: E402
    DischargeQAAgent,
    QuestionBank,
    QuestionBankEntry,
    retrieve_patient_discharge_context,
)
from customagents.discharge_qa.fhir_context import build_discharge_context_from_bundle  # noqa: E402
from services.medplum_client import MedplumSettings, ReadOnlyMedplumClient  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATIENT_ID = "22222222-2222-2222-2222-222222222222"


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _mock_session(agent: DischargeQAAgent):
    messages: list[dict[str, str]] = []

    class _FakeContextManager:
        def clear(self):
            messages.clear()

        def set_system_prompt(self, prompt: str):
            messages.append({"role": "system", "content": prompt})

        def add_user_message(self, content: str):
            messages.append({"role": "user", "content": content})

        def get_messages(self):
            return list(messages)

    agent.session.context_manager = _FakeContextManager()
    agent.session.start_mlflow_run = lambda *a, **kw: None
    agent.session.end_mlflow_run = lambda *a, **kw: None
    return messages


def _mock_medplum_client(
    *,
    patient: dict | None = None,
    docs: list[dict] | None = None,
    flags: list[dict] | None = None,
    procedures: list[dict] | None = None,
    meds: list[dict] | None = None,
    fhir_methods: list[str] | None = None,
    auth_fails: bool = False,
) -> ReadOnlyMedplumClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            if auth_fails:
                return httpx.Response(401, json={"error": "invalid"})
            return httpx.Response(200, json={"code": "auth-code"})
        if request.url.path == "/oauth2/token":
            return httpx.Response(
                200,
                json={"access_token": "tok-secret-999", "expires_in": 3600},
            )
        if request.url.path.startswith("/fhir/R4/"):
            if fhir_methods is not None:
                fhir_methods.append(request.method)
            if request.url.path == f"/fhir/R4/Patient/{TEST_PATIENT_ID}":
                if patient is None:
                    return httpx.Response(404, json={})
                return httpx.Response(200, json=patient)
            rtype = request.url.path.split("/fhir/R4/", 1)[1].split("/", 1)[0]
            mapping = {
                "Patient": [patient] if patient else [],
                "DocumentReference": docs or [],
                "Flag": flags or [],
                "Procedure": procedures or [],
                "MedicationRequest": meds or [],
                "EpisodeOfCare": [{"resourceType": "EpisodeOfCare", "id": "ep-1", "status": "active"}],
                "QuestionnaireResponse": [],
                "Observation": [],
                "RiskAssessment": [],
            }
            items = mapping.get(rtype, [])
            return httpx.Response(
                200,
                json={"resourceType": "Bundle", "entry": [{"resource": r} for r in items]},
            )
        return httpx.Response(404, json={})

    settings = MedplumSettings(
        base="https://app.pattacare.com/fhir/R4",
        email="clinician@example.test",
        password="synthetic-secret-password",
        project="PattaCare",
    )
    return ReadOnlyMedplumClient(settings=settings, transport=httpx.MockTransport(handler))


@pytest.fixture
def framework_config():
    return load_config(PROJECT_ROOT)


class TestDischargeQAMedplumIntegration:
    @pytest.mark.asyncio
    async def test_retrieves_patient_context_and_answers_with_llm(self, framework_config, monkeypatch):
        fhir_methods: list[str] = []
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID, "gender": "female"},
            procedures=[{
                "resourceType": "Procedure",
                "id": "proc-1",
                "code": {"text": "Total Knee Replacement"},
                "performedDateTime": "2026-12-28T09:00:00Z",
            }],
            docs=[{
                "resourceType": "DocumentReference",
                "id": "doc-tkr-1",
                "status": "current",
                "type": {"text": "Discharge Instructions"},
                "content": [{"attachment": {"data": _b64("Keep the knee bandage dry for 48 hours after surgery.")}}],
            }],
            meds=[{
                "resourceType": "MedicationRequest",
                "id": "med-1",
                "status": "active",
                "medicationCodeableConcept": {"text": "Paracetamol 500 mg"},
                "dosageInstruction": [{"text": "Take 1 tablet every 6 hours as needed"}],
            }],
            fhir_methods=fhir_methods,
        )

        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        captured_messages = _mock_session(agent)

        llm_reply = json.dumps({
            "decision": "answer",
            "category": "wound_care",
            "reply_text": "Keep your knee bandage dry for 48 hours after surgery.",
            "source_reference": "DocumentReference/doc-tkr-1",
            "source_quote": "Keep the knee bandage dry for 48 hours after surgery.",
            "handoff_reason": None,
        })

        async def _fake_loop():
            yield SimpleNamespace(type=AgentEventType.TEXT_COMPLETE, data={"content": llm_reply})

        monkeypatch.setattr(agent, "_agentic_loop", _fake_loop)

        res = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "When can I wet my knee bandage?",
        )
        await medplum.aclose()

        assert res.decision == "answer"
        assert res.source_reference == "DocumentReference/doc-tkr-1"
        assert res.source_quote == "Keep the knee bandage dry for 48 hours after surgery."
        assert all(m == "GET" for m in fhir_methods)
        # Never expose credentials or access tokens to the LLM
        joined = json.dumps(captured_messages)
        assert "synthetic-secret-password" not in joined
        assert "tok-secret-999" not in joined

    @pytest.mark.asyncio
    async def test_retrieves_context_and_uses_approved_question_bank(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            procedures=[{"resourceType": "Procedure", "id": "p1", "code": {"text": "Total Knee Replacement"}}],
            docs=[{
                "resourceType": "DocumentReference",
                "id": "doc-1",
                "status": "current",
                "content": [{"attachment": {"title": "Keep the knee bandage dry for 48 hours."}}],
            }],
        )
        bank = QuestionBank([
            QuestionBankEntry(
                id="TKR-01",
                surgery_type="TKR",
                category="wound_care",
                question="Can I take a bath today or do I need to keep the knee bandage dry?",
                approved_answer="Keep the knee bandage dry for 48 hours after surgery.",
                expected_decision="ANSWER",
                source_reference="DocumentReference/doc-1",
            )
        ])
        agent = DischargeQAAgent(framework_config, question_bank=bank, medplum_client=medplum)
        res = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "Can I take a bath today or keep the knee bandage dry?",
        )
        await medplum.aclose()

        assert res.decision == "answer"
        assert res.source_reference == "DocumentReference/doc-1"

    @pytest.mark.asyncio
    async def test_missing_patient_returns_handoff(self, framework_config):
        medplum = _mock_medplum_client(patient=None)
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "When can I shower?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "unclear"

    @pytest.mark.asyncio
    async def test_missing_documents_returns_handoff(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            docs=[],
        )
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "When can I shower?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "not_in_instructions"

    @pytest.mark.asyncio
    async def test_conflicting_documents_return_handoff(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            docs=[
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-a",
                    "status": "current",
                    "content": [{"attachment": {"data": _b64("Keep the dressing dry for 7 days.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-b",
                    "status": "current",
                    "content": [{"attachment": {"data": _b64("You may shower after 48 hours.")}}],
                },
            ],
        )
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "Can I shower today?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "conflicting"

    @pytest.mark.asyncio
    async def test_active_flag_returns_handoff(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            flags=[{"resourceType": "Flag", "id": "flag-1", "status": "active", "code": {"text": "High Fever Alert"}}],
            docs=[{
                "resourceType": "DocumentReference",
                "id": "doc-1",
                "status": "current",
                "content": [{"attachment": {"data": _b64("Eat soft home food.")}}],
            }],
        )
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "Can I eat rice today?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "symptom"

    @pytest.mark.asyncio
    async def test_medplum_auth_failure_fails_closed_to_handoff(self, framework_config):
        medplum = _mock_medplum_client(auth_fails=True)
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "When can I shower?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "unclear"

    @pytest.mark.asyncio
    async def test_emergency_escalates_even_with_medplum_configured(self, framework_config):
        medplum = _mock_medplum_client(auth_fails=True)
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "I have severe chest pain and cannot breathe.",
        )
        await medplum.aclose()

        assert res.decision == "escalate"
        assert res.source_reference is None
        assert res.source_quote is None

    @pytest.mark.asyncio
    async def test_retrieve_patient_discharge_context_helper(self):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID, "gender": "male"},
            procedures=[{"resourceType": "Procedure", "id": "p1", "code": {"text": "Laparoscopic Cholecystectomy"}}],
            docs=[{"resourceType": "DocumentReference", "id": "d1", "status": "current", "description": "Eat low-fat meals."}],
        )
        ctx = await retrieve_patient_discharge_context(medplum, TEST_PATIENT_ID)
        await medplum.aclose()

        assert ctx.patient_found is True
        assert ctx.patient_context["surgery_type"] == "LAP_CHOLE"
        assert len(ctx.approved_instructions) == 1
        assert ctx.approved_instructions[0].source_reference == "DocumentReference/d1"

    @pytest.mark.asyncio
    async def test_cross_patient_isolation_no_data_leakage(self, framework_config, monkeypatch):
        patient_a = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        patient_b = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/auth/login":
                return httpx.Response(200, json={"code": "auth-code"})
            if request.url.path == "/oauth2/token":
                return httpx.Response(200, json={"access_token": "tok-iso", "expires_in": 3600})
            if request.url.path == f"/fhir/R4/Patient/{patient_a}":
                return httpx.Response(200, json={"resourceType": "Patient", "id": patient_a})
            if request.url.path == f"/fhir/R4/Patient/{patient_b}":
                return httpx.Response(200, json={"resourceType": "Patient", "id": patient_b})
            if request.url.path.startswith("/fhir/R4/"):
                rtype = request.url.path.split("/fhir/R4/", 1)[1]
                subj = request.url.params.get("subject") or request.url.params.get("patient") or ""
                if patient_a in subj:
                    data = {
                        "Procedure": [{"resourceType": "Procedure", "id": "pa-1", "subject": {"reference": f"Patient/{patient_a}"}, "code": {"text": "Total Knee Replacement"}}],
                        "DocumentReference": [{"resourceType": "DocumentReference", "id": "doc-a", "subject": {"reference": f"Patient/{patient_a}"}, "status": "current", "content": [{"attachment": {"data": _b64("PATIENT_A_KNEE_INSTRUCTION: Keep knee dry 48 hours.")}}]}],
                    }.get(rtype, [])
                elif patient_b in subj:
                    data = {
                        "Procedure": [{"resourceType": "Procedure", "id": "pb-1", "subject": {"reference": f"Patient/{patient_b}"}, "code": {"text": "Laparoscopic Cholecystectomy"}}],
                        "DocumentReference": [{"resourceType": "DocumentReference", "id": "doc-b", "subject": {"reference": f"Patient/{patient_b}"}, "status": "current", "content": [{"attachment": {"data": _b64("PATIENT_B_GALLBLADDER_INSTRUCTION: Eat low-fat soft meals.")}}]}],
                    }.get(rtype, [])
                else:
                    data = []
                return httpx.Response(200, json={"resourceType": "Bundle", "entry": [{"resource": r} for r in data]})
            return httpx.Response(404, json={})

        medplum = ReadOnlyMedplumClient(
            settings=MedplumSettings(base="https://app.pattacare.com/fhir/R4", email="u@test", password="pw", project="PattaCare"),
            transport=httpx.MockTransport(handler),
        )
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        captured_messages = _mock_session(agent)

        async def _loop_a():
            yield SimpleNamespace(type=AgentEventType.TEXT_COMPLETE, data={"content": json.dumps({
                "decision": "answer",
                "category": "wound_care",
                "reply_text": "Keep knee dry 48 hours.",
                "source_reference": "DocumentReference/doc-a",
                "source_quote": "PATIENT_A_KNEE_INSTRUCTION: Keep knee dry 48 hours.",
                "handoff_reason": None,
            })})

        monkeypatch.setattr(agent, "_agentic_loop", _loop_a)
        res_a = await agent.answer_for_patient(patient_a, "Can I wet my knee?")
        assert res_a.decision == "answer"
        assert "PATIENT_A_KNEE_INSTRUCTION" in (res_a.source_quote or "")

        async def _loop_b():
            yield SimpleNamespace(type=AgentEventType.TEXT_COMPLETE, data={"content": json.dumps({
                "decision": "answer",
                "category": "diet",
                "reply_text": "Eat low-fat soft meals.",
                "source_reference": "DocumentReference/doc-b",
                "source_quote": "PATIENT_B_GALLBLADDER_INSTRUCTION: Eat low-fat soft meals.",
                "handoff_reason": None,
            })})

        monkeypatch.setattr(agent, "_agentic_loop", _loop_b)
        res_b = await agent.answer_for_patient(patient_b, "What can I eat?")
        await medplum.aclose()

        assert res_b.decision == "answer"
        assert "PATIENT_B_GALLBLADDER_INSTRUCTION" in (res_b.source_quote or "")
        # Patient A's context was cleared and never appears in Patient B's prompt messages
        b_prompt = json.dumps(captured_messages)
        assert "PATIENT_A_KNEE_INSTRUCTION" not in b_prompt
        assert patient_a not in b_prompt

    @pytest.mark.asyncio
    async def test_document_approval_filtering_excludes_unapproved_and_drafts(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            docs=[
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-superseded",
                    "status": "superseded",
                    "content": [{"attachment": {"data": _b64("Old superseded instruction.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-prelim",
                    "status": "current",
                    "docStatus": "preliminary",
                    "content": [{"attachment": {"data": _b64("Unapproved preliminary instruction.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-draft-tag",
                    "status": "current",
                    "meta": {"tag": [{"code": "draft"}]},
                    "content": [{"attachment": {"data": _b64("Draft tagged instruction.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-unapproved-ext",
                    "status": "current",
                    "extension": [{"url": "https://pattacare.com/fhir/approved", "valueBoolean": False}],
                    "content": [{"attachment": {"data": _b64("Unapproved extension instruction.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-approved",
                    "status": "current",
                    "docStatus": "final",
                    "content": [{"attachment": {"data": _b64("Approved: Keep the surgical incision dry for 48 hours.")}}],
                },
            ],
        )
        ctx = await retrieve_patient_discharge_context(medplum, TEST_PATIENT_ID)
        await medplum.aclose()

        assert len(ctx.approved_instructions) == 1
        assert ctx.approved_instructions[0].source_reference == "DocumentReference/doc-approved"
        assert "Keep the surgical incision dry for 48 hours" in ctx.approved_instructions[0].text

    @pytest.mark.asyncio
    async def test_bank_answer_rejected_when_patient_has_no_matching_approved_doc(self, framework_config):
        # Even if QuestionBank has an approved_answer, if the patient has NO approved
        # DocumentReference in Medplum, DischargeQAAgent must fail closed to HANDOFF.
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            procedures=[{"resourceType": "Procedure", "id": "p1", "code": {"text": "Total Knee Replacement"}}],
            docs=[],
        )
        bank = QuestionBank([
            QuestionBankEntry(
                id="TKR-01",
                surgery_type="TKR",
                category="wound_care",
                question="Can I take a bath today or do I need to keep the knee bandage dry?",
                approved_answer="Keep the knee bandage dry for 48 hours after surgery.",
                expected_decision="ANSWER",
                source_reference="DocumentReference/doc-1",
            )
        ])
        agent = DischargeQAAgent(framework_config, question_bank=bank, medplum_client=medplum)
        res = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "Can I take a bath today or keep the knee bandage dry?",
        )
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "not_in_instructions"
        assert res.source_quote is None


class TestEndToEndDischargeQAFlow:
    @pytest.mark.asyncio
    async def test_e2e_retrieve_extract_infer_match_validate_answer_handoff_escalate(
        self,
        framework_config,
    ):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID, "gender": "female"},
            procedures=[
                {
                    "resourceType": "Procedure",
                    "id": "proc-tkr-1",
                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                    "code": {"text": "Total Knee Replacement"},
                }
            ],
            docs=[
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-tkr-approved",
                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                    "status": "current",
                    "docStatus": "final",
                    "content": [
                        {
                            "attachment": {
                                "data": _b64("Keep the knee bandage dry for 48 hours after surgery.")
                            }
                        }
                    ],
                }
            ],
        )
        bank = QuestionBank([
            QuestionBankEntry(
                id="TKR-01",
                surgery_type="TKR",
                category="wound_care",
                question="Can I take a bath today or do I need to keep the knee bandage dry?",
                approved_answer="Keep the knee bandage dry for 48 hours after surgery.",
                expected_decision="ANSWER",
                source_reference="DocumentReference/doc-tkr-approved",
            ),
            QuestionBankEntry(
                id="TKR-22",
                surgery_type="TKR",
                category="activity",
                question="Is it okay for me to fly to another city next week?",
                approved_answer=None,
                expected_decision="HANDOFF",
                source_reference=None,
            ),
        ])
        agent = DischargeQAAgent(framework_config, question_bank=bank, medplum_client=medplum)

        # 1-6a: Valid ANSWER grounded in patient's approved DocumentReference
        ans = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "Can I take a bath today or keep the knee bandage dry?",
        )
        assert ans.decision == "answer"
        assert ans.source_reference == "DocumentReference/doc-tkr-approved"
        assert ans.source_quote == "Keep the knee bandage dry for 48 hours after surgery."

        # 1-6b: Unsupported / HANDOFF question
        hoff = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "Is it okay for me to fly to another city next week?",
        )
        assert hoff.decision == "handoff"
        assert hoff.source_quote is None

        # 1-6c: Emergency ESCALATE
        esc = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "I have severe chest pain and trouble breathing.",
        )
        assert esc.decision == "escalate"
        assert esc.source_quote is None
        await medplum.aclose()

    @pytest.mark.asyncio
    async def test_text_plain_attachment_extraction_and_medication_handoff(self, framework_config):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            docs=[
                {
                    "resourceType": "DocumentReference",
                    "id": "doc-plain-1",
                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                    "status": "current",
                    "docStatus": "final",
                    "content": [
                        {
                            "attachment": {
                                "contentType": "text/plain",
                                "data": "Walk gently for 10 minutes twice daily.",
                            }
                        }
                    ],
                }
            ],
        )
        ctx = await retrieve_patient_discharge_context(medplum, TEST_PATIENT_ID)
        assert len(ctx.approved_instructions) == 1
        assert ctx.approved_instructions[0].text == "Walk gently for 10 minutes twice daily."

        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(
            TEST_PATIENT_ID,
            "Can I stop taking my blood thinner early?",
        )
        await medplum.aclose()
        assert res.decision == "handoff"
        assert res.source_quote is None



class TestDischargeInstructionExtractionAndProvenance:
    """Tests for DocumentReference extraction, SBAR/ABDM filtering, and EpisodeOfCare provenance."""

    def test_excludes_abdm_external_and_sbar_handover_documents(self):
        bundle = {
            "patient": {"resourceType": "Patient", "id": TEST_PATIENT_ID},
            "resources": {
                "DocumentReference": [
                    {
                        "resourceType": "DocumentReference",
                        "id": "abdm-1",
                        "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                        "status": "current",
                        "type": {
                            "coding": [
                                {
                                    "system": "https://pattacare.com/fhir/CodeSystem/abdm-record",
                                    "code": "abdm-hiu-external-record",
                                }
                            ],
                            "text": "DischargeSummary",
                        },
                        "description": "External HIU Discharge Summary",
                        "extension": [
                            {
                                "url": "https://pattacare.com/fhir/StructureDefinition/abdm-hiu-external-record",
                                "valueString": "{\"raw\": \"external\"}",
                            }
                        ],
                        "content": [{"attachment": {"title": "DischargeSummary"}}],
                    },
                    {
                        "resourceType": "DocumentReference",
                        "id": "sbar-1",
                        "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                        "status": "current",
                        "docStatus": "final",
                        "category": [{"coding": [{"code": "clinical-note"}]}],
                        "type": {
                            "coding": [{"system": "http://loinc.org", "code": "11506-3"}],
                            "text": "Post-Operative SBAR Clinical Handover Note",
                        },
                        "content": [
                            {
                                "attachment": {
                                    "contentType": "text/plain",
                                    "data": _b64("SBAR Situation: Post-op day 1 vitals stable."),
                                }
                            }
                        ],
                    },
                ],
                "EpisodeOfCare": [],
                "Provenance": [],
            },
        }
        ctx = build_discharge_context_from_bundle(bundle)
        assert ctx.patient_found is True
        assert ctx.approved_instructions == []

    def test_extracts_data_uri_description_and_extension_without_generic_title(self):
        bundle = {
            "patient": {"resourceType": "Patient", "id": TEST_PATIENT_ID},
            "resources": {
                "DocumentReference": [
                    {
                        "resourceType": "DocumentReference",
                        "id": "doc-data-uri",
                        "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                        "status": "current",
                        "docStatus": "final",
                        "content": [
                            {
                                "attachment": {
                                    "url": f"data:text/plain;base64,{_b64('Shower gently after 48 hours.')}",
                                    "title": "DischargeSummary",
                                }
                            }
                        ],
                    },
                    {
                        "resourceType": "DocumentReference",
                        "id": "doc-ext-only",
                        "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                        "status": "current",
                        "docStatus": "final",
                        "content": [{"attachment": {"title": "DischargeSummary"}}],
                        "extension": [
                            {
                                "url": "https://pattacare.com/fhir/StructureDefinition/discharge-instruction-text",
                                "valueString": "Keep the incision clean and dry.",
                            }
                        ],
                    },
                    {
                        "resourceType": "DocumentReference",
                        "id": "doc-empty-generic-title-only",
                        "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                        "status": "current",
                        "docStatus": "final",
                        "description": "DischargeSummary",
                        "content": [{"attachment": {"title": "DischargeSummary"}}],
                    },
                ],
                "EpisodeOfCare": [],
                "Provenance": [],
            },
        }
        ctx = build_discharge_context_from_bundle(bundle)
        refs = {ins.source_reference: ins.text for ins in ctx.approved_instructions}
        assert refs == {
            "DocumentReference/doc-data-uri": "Shower gently after 48 hours.",
            "DocumentReference/doc-ext-only": "Keep the incision clean and dry.",
        }

    @pytest.mark.asyncio
    async def test_same_origin_binary_attachment_url_fetched_via_get_only(self):
        binary_id = "bin-123"
        methods_seen: list[str] = []
        external_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal external_called
            if request.url.host != "app.pattacare.com":
                external_called = True
                return httpx.Response(500, json={})
            methods_seen.append(request.method)
            if request.url.path == "/auth/login":
                return httpx.Response(200, json={"code": "auth-code"})
            if request.url.path == "/oauth2/token":
                return httpx.Response(200, json={"access_token": "tok-bin", "expires_in": 3600})
            if request.url.path == f"/fhir/R4/Patient/{TEST_PATIENT_ID}":
                return httpx.Response(200, json={"resourceType": "Patient", "id": TEST_PATIENT_ID})
            if request.url.path == f"/fhir/R4/Binary/{binary_id}":
                return httpx.Response(
                    200,
                    json={
                        "resourceType": "Binary",
                        "id": binary_id,
                        "contentType": "text/plain",
                        "data": _b64("You may take a brief warm shower after 72 hours."),
                    },
                )
            if request.url.path == "/fhir/R4/DocumentReference":
                return httpx.Response(
                    200,
                    json={
                        "resourceType": "Bundle",
                        "entry": [
                            {
                                "resource": {
                                    "resourceType": "DocumentReference",
                                    "id": "doc-bin",
                                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                                    "status": "current",
                                    "docStatus": "final",
                                    "content": [
                                        {
                                            "attachment": {
                                                "url": f"https://app.pattacare.com/fhir/R4/Binary/{binary_id}",
                                            }
                                        }
                                    ],
                                }
                            },
                            {
                                "resource": {
                                    "resourceType": "DocumentReference",
                                    "id": "doc-external-url",
                                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                                    "status": "current",
                                    "docStatus": "final",
                                    "content": [
                                        {
                                            "attachment": {
                                                "url": "https://evil.example.com/Binary/999",
                                            }
                                        }
                                    ],
                                }
                            },
                        ],
                    },
                )
            if request.url.path.startswith("/fhir/R4/"):
                return httpx.Response(200, json={"resourceType": "Bundle", "entry": []})
            return httpx.Response(404, json={})

        medplum = ReadOnlyMedplumClient(
            settings=MedplumSettings(
                base="https://app.pattacare.com/fhir/R4",
                email="u@test",
                password="pw",
                project="PattaCare",
            ),
            transport=httpx.MockTransport(handler),
        )
        ctx = await retrieve_patient_discharge_context(medplum, TEST_PATIENT_ID)
        await medplum.aclose()

        assert external_called is False
        assert all(m in ("GET", "POST") for m in methods_seen)
        # Only GET for /fhir/R4/* (POST is only auth/login and oauth2/token)
        assert len(ctx.approved_instructions) == 1
        assert ctx.approved_instructions[0].source_reference == "DocumentReference/doc-bin"
        assert ctx.approved_instructions[0].text == "You may take a brief warm shower after 72 hours."

    def test_episode_discharge_note_requires_verified_approval_and_provenance(self):
        ep_id = "ep-100"
        base_episode = {
            "resourceType": "EpisodeOfCare",
            "id": ep_id,
            "patient": {"reference": f"Patient/{TEST_PATIENT_ID}"},
            "status": "finished",
            "extension": [
                {
                    "url": "https://pattacare.com/fhir/StructureDefinition/discharge-note",
                    "valueString": "Keep surgical dressing dry for 48 hours.",
                },
                {
                    "url": "https://pattacare.com/fhir/StructureDefinition/discharged-by",
                    "valueReference": {"reference": "Practitioner/prac-1", "display": "Dr. A"},
                },
                {
                    "url": "https://pattacare.com/fhir/StructureDefinition/discharge-date",
                    "valueDate": "2026-12-30",
                },
            ],
        }

        # 1. Missing Provenance -> rejected
        ctx_no_prov = build_discharge_context_from_bundle({
            "patient": {"resourceType": "Patient", "id": TEST_PATIENT_ID},
            "resources": {"EpisodeOfCare": [base_episode], "DocumentReference": [], "Provenance": []},
        })
        assert ctx_no_prov.approved_instructions == []

        # 2. Mismatched Practitioner in Provenance -> rejected
        ctx_mismatch = build_discharge_context_from_bundle({
            "patient": {"resourceType": "Patient", "id": TEST_PATIENT_ID},
            "resources": {
                "EpisodeOfCare": [base_episode],
                "DocumentReference": [],
                "Provenance": [
                    {
                        "resourceType": "Provenance",
                        "id": "prov-bad",
                        "target": [{"reference": f"EpisodeOfCare/{ep_id}"}],
                        "activity": {"text": "discharge"},
                        "agent": [{"who": {"reference": "Practitioner/other"}}],
                    }
                ],
            },
        })
        assert ctx_mismatch.approved_instructions == []

        # 3. Verified status=finished + discharged-by + discharge-date + matching Provenance -> accepted
        ctx_ok = build_discharge_context_from_bundle({
            "patient": {"resourceType": "Patient", "id": TEST_PATIENT_ID},
            "resources": {
                "EpisodeOfCare": [base_episode],
                "DocumentReference": [],
                "Provenance": [
                    {
                        "resourceType": "Provenance",
                        "id": "prov-ok",
                        "target": [{"reference": f"EpisodeOfCare/{ep_id}"}],
                        "activity": {"text": "discharge"},
                        "agent": [{"who": {"reference": "Practitioner/prac-1"}}],
                    }
                ],
            },
        })
        assert len(ctx_ok.approved_instructions) == 1
        assert ctx_ok.approved_instructions[0].source_reference == f"EpisodeOfCare/{ep_id}"
        assert ctx_ok.approved_instructions[0].text == "Keep surgical dressing dry for 48 hours."

    @pytest.mark.asyncio
    async def test_missing_approved_instructions_when_only_sbar_and_abdm_exist_returns_handoff(
        self, framework_config
    ):
        medplum = _mock_medplum_client(
            patient={"resourceType": "Patient", "id": TEST_PATIENT_ID},
            docs=[
                {
                    "resourceType": "DocumentReference",
                    "id": "sbar-only",
                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                    "status": "current",
                    "docStatus": "final",
                    "category": [{"coding": [{"code": "clinical-note"}]}],
                    "type": {
                        "coding": [{"system": "http://loinc.org", "code": "11506-3"}],
                        "text": "Post-Operative SBAR Clinical Handover Note",
                    },
                    "content": [{"attachment": {"data": _b64("Internal SBAR handover text.")}}],
                },
                {
                    "resourceType": "DocumentReference",
                    "id": "abdm-only",
                    "subject": {"reference": f"Patient/{TEST_PATIENT_ID}"},
                    "status": "current",
                    "type": {"coding": [{"code": "abdm-hiu-external-record"}]},
                    "content": [{"attachment": {"title": "DischargeSummary"}}],
                },
            ],
        )
        agent = DischargeQAAgent(framework_config, medplum_client=medplum)
        res = await agent.answer_for_patient(TEST_PATIENT_ID, "Can I take a bath after surgery?")
        await medplum.aclose()

        assert res.decision == "handoff"
        assert res.handoff_reason == "not_in_instructions"
        assert res.source_reference is None
        assert res.source_quote is None

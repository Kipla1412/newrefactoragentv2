from __future__ import annotations

import json
from typing import AsyncGenerator

from agent.agent import Agent
from agent.events import AgentEvent, AgentEventType, AgentType
from prompts.system import get_system_prompt
from services.medplum_client import (
    MedplumAuthError,
    MedplumRequestError,
    ReadOnlyMedplumClient,
)
from skills import SkillRegistry

from .fhir_context import retrieve_patient_discharge_context
from .prompts import DISCHARGE_QA_PROMPT
from .question_bank import QuestionBank, QuestionBankEntry, infer_surgery_type, load_question_bank
from .safety import (
    build_escalate_response,
    build_fail_closed_handoff,
    classify_fallback_handoff,
    detect_deterministic_emergency,
    validate_and_enforce_response,
)
from .schemas import DischargeQARequest, DischargeQAResponse, HandoffReason


class DischargeQAAgent(Agent):
    """Post-discharge surgical Q&A agent grounded in approved discharge instructions.

    Follows the standard Agent lifecycle (Config, Session, _agentic_loop, MLflow)
    and optionally retrieves read-only patient-specific FHIR context via an injected
    ReadOnlyMedplumClient (GET-only, no credentials exposed to the LLM).
    """

    def __init__(
        self,
        config,
        session=None,
        skill_registry: SkillRegistry | None = None,
        question_bank: QuestionBank | None = None,
        medplum_client: ReadOnlyMedplumClient | None = None,
    ):
        super().__init__(
            config=config,
            system_prompt=DISCHARGE_QA_PROMPT,
            agent_type=AgentType.DISCHARGE_QA,
            skill_registry=skill_registry,
        )
        # Never expose tools to DischargeQAAgent
        self.allowed_tool_names = []
        self.question_bank: QuestionBank = (
            question_bank if question_bank is not None else load_question_bank()
        )
        self.medplum_client: ReadOnlyMedplumClient | None = medplum_client
        if session is not None:
            self.session = session

    def _format_user_payload(self, request: DischargeQARequest) -> str:
        instructions_payload = [
            {
                "source_reference": item.source_reference,
                "title": item.title,
                "text": item.text,
            }
            for item in request.approved_instructions
        ]
        return (
            "Respond with strict JSON only using the supplied untrusted data.\n\n"
            f"<patient_language>{request.patient_language}</patient_language>\n\n"
            f"<patient_context>\n{json.dumps(request.patient_context, ensure_ascii=False)}\n</patient_context>\n\n"
            f"<clinical_context>\n{json.dumps(request.clinical_context, ensure_ascii=False)}\n</clinical_context>\n\n"
            f"<approved_instructions>\n{json.dumps(instructions_payload, ensure_ascii=False)}\n</approved_instructions>\n\n"
            f"<patient_message>\n{request.question}\n</patient_message>"
        )

    @staticmethod
    def _handoff_reason_for_entry(entry: QuestionBankEntry) -> HandoffReason:
        q_lower = entry.question.lower()
        if "conflict" in q_lower:
            return "conflicting"
        if entry.category == "symptom":
            return "symptom"
        return "not_in_instructions"

    def _resolve_from_question_bank(
        self,
        request: DischargeQARequest,
    ) -> DischargeQAResponse | None:
        """Separate question-bank lookup step before core LLM reasoning."""
        if not self.question_bank.is_valid:
            return None

        surgery_type = infer_surgery_type(request.patient_context, request.question)
        match = self.question_bank.find_best_match(
            request.question,
            surgery_type=surgery_type,
        )
        if match is None:
            return None

        entry = match.entry
        if entry.expected_decision == "ESCALATE":
            return build_escalate_response(category=entry.category)

        if entry.expected_decision == "HANDOFF":
            return build_fail_closed_handoff(
                reason=self._handoff_reason_for_entry(entry),
                category=entry.category,
            )

        # expected_decision == "ANSWER": only use bank answer if clinician-approved
        approved_text = (entry.approved_answer or "").strip()
        source_ref = (entry.source_reference or "").strip()
        if approved_text and source_ref:
            if request.approved_instructions:
                # Validate bank entry against the patient's own approved instructions
                matched_ins = next(
                    (
                        ins
                        for ins in request.approved_instructions
                        if ins.source_reference == source_ref or approved_text in ins.text
                    ),
                    None,
                )
                if matched_ins is not None:
                    return DischargeQAResponse(
                        decision="answer",
                        category=entry.category,
                        reply_text=approved_text,
                        source_reference=matched_ins.source_reference,
                        source_quote=approved_text if approved_text in matched_ins.text else matched_ins.text,
                        handoff_reason=None,
                    )
                # Fall through to core reasoning over the patient's own instructions
                return None

            # Standalone QuestionBank mode (no patient_id / no Medplum instructions)
            if not request.patient_id:
                return DischargeQAResponse(
                    decision="answer",
                    category=entry.category,
                    reply_text=approved_text,
                    source_reference=source_ref,
                    source_quote=approved_text,
                    handoff_reason=None,
                )

        # Approved answer is not yet populated in the bank: if no live instructions
        # were supplied by the backend, fail closed to HANDOFF.
        if not request.approved_instructions:
            fb_cat, fb_reason = classify_fallback_handoff(request.question)
            cat = entry.category if entry.category != "other" else fb_cat
            reason: HandoffReason = "symptom" if cat == "symptom" else fb_reason
            return build_fail_closed_handoff(
                reason=reason,
                category=cat,
            )
        return None

    async def _enrich_from_medplum(
        self,
        request: DischargeQARequest,
    ) -> tuple[DischargeQARequest | None, DischargeQAResponse | None]:
        """Retrieve patient-specific FHIR context via ReadOnlyMedplumClient when needed."""
        if not request.patient_id or request.approved_instructions:
            return request, None
        if self.medplum_client is None:
            return None, build_fail_closed_handoff(reason="not_in_instructions")

        try:
            ctx = await retrieve_patient_discharge_context(
                self.medplum_client,
                request.patient_id,
            )
        except (MedplumAuthError, MedplumRequestError, ValueError):
            return None, build_fail_closed_handoff(reason="unclear")

        if not ctx.patient_found:
            return None, build_fail_closed_handoff(reason="unclear")

        if ctx.has_conflict:
            return None, build_fail_closed_handoff(reason="conflicting")

        if ctx.has_active_flag:
            return None, build_fail_closed_handoff(reason="symptom", category="symptom")

        enriched = DischargeQARequest(
            question=request.question,
            patient_id=request.patient_id,
            approved_instructions=ctx.approved_instructions,
            clinical_context={**ctx.clinical_context, **request.clinical_context},
            patient_language=request.patient_language,
            patient_context={**ctx.patient_context, **request.patient_context},
        )
        return enriched, None

    async def _run_core_reasoning(
        self,
        request: DischargeQARequest,
        *,
        pre_escalate: bool,
    ) -> DischargeQAResponse:
        if not self.session.context_manager:
            await self.session.initialize()

        self.session.agent_name = "DischargeQAAgent"
        self.session.context_manager.clear()

        full_system_prompt = get_system_prompt(
            config=self.config,
            role_prompt=self.system_prompt,
        )
        self.session.context_manager.set_system_prompt(full_system_prompt)
        self.session.context_manager.add_user_message(self._format_user_payload(request))

        self.session.start_mlflow_run("Discharge QA Request")
        response_text = ""

        try:
            async for event in self._agentic_loop():
                if event.type == AgentEventType.TEXT_DELTA:
                    response_text += event.data.get("content", "")
                elif event.type == AgentEventType.TEXT_COMPLETE:
                    response_text = event.data.get("content", "")
        except Exception:
            return build_fail_closed_handoff(reason="unclear")
        finally:
            self.session.end_mlflow_run()

        return validate_and_enforce_response(
            response_text,
            request=request,
            pre_escalate=pre_escalate,
        )

    async def answer(self, request: DischargeQARequest) -> DischargeQAResponse:
        """Evaluate a patient's post-discharge question and return a structured decision."""
        # 1. Deterministic pre-execution emergency boundary (cannot be overridden by LLM)
        is_emergency, _ = detect_deterministic_emergency(request.question)
        if is_emergency:
            return build_escalate_response()

        # 2. Retrieve patient-specific read-only FHIR context if patient_id is provided
        enriched_req, gate_response = await self._enrich_from_medplum(request)
        if gate_response is not None:
            return gate_response
        active_req = enriched_req or request

        # 3. Question-bank retrieval (kept separate from core LLM reasoning)
        bank_response = self._resolve_from_question_bank(active_req)
        if bank_response is not None:
            return bank_response

        # 4. If no approved instructions were supplied, fail closed to handoff
        if not active_req.approved_instructions:
            if not self.question_bank.is_valid:
                return build_fail_closed_handoff(reason="unclear")
            fb_cat, fb_reason = classify_fallback_handoff(active_req.question)
            return build_fail_closed_handoff(reason=fb_reason, category=fb_cat)

        # 5. Core LLM reasoning grounded in supplied approved_instructions
        return await self._run_core_reasoning(active_req, pre_escalate=is_emergency)

    async def answer_for_patient(
        self,
        patient_id: str,
        question: str,
        *,
        patient_language: str = "en",
    ) -> DischargeQAResponse:
        """Convenience wrapper for patient-scoped Discharge QA using ReadOnlyMedplumClient."""
        return await self.answer(
            DischargeQARequest(
                patient_id=patient_id,
                question=question,
                patient_language=patient_language,
            )
        )

    async def run(
        self,
        message: str = "",
        request: DischargeQARequest | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Standard streaming entry point yielding AgentEvents."""
        req = request or DischargeQARequest(question=message)
        yield AgentEvent.agent_start(req.question, self.agent_type_for_events())
        result = await self.answer(req)
        payload = result.model_dump_json()
        yield AgentEvent(
            type=AgentEventType.TEXT_COMPLETE,
            data={"content": payload},
        )
        yield AgentEvent.agent_end(payload, agent=self.agent_type_for_events())

    async def __aenter__(self):
        if not self.session.context_manager:
            await self.session.initialize()
        return self

"""Discharge QA chat endpoint (AgentType.DISCHARGE_QA)."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from agent.events import AgentType
from api.auth import require_permission
from customagents.discharge_qa.fhir_context import retrieve_patient_discharge_context
from customagents.discharge_qa.safety import (
    build_escalate_response,
    build_fail_closed_handoff,
    detect_deterministic_emergency,
)
from customagents.discharge_qa.schemas import DischargeQARequest
from customagents.factory import AgentFactory
from services.medplum_client import (
    MedplumAuthError,
    MedplumRequestError,
    ReadOnlyMedplumClient,
)
from utils.logging_config import get_logger

logger = get_logger(__name__)

AGENT_NAME = AgentType.DISCHARGE_QA.value

router = APIRouter(prefix="/agent", tags=["Discharge QA"])


class DischargeQAChatRequest(BaseModel):
    patient_id: str | None = None
    question: str | None = None
    session_id: str | None = None
    patient_language: str = "en"


class DischargeQAChatResponse(BaseModel):
    decision: Literal["answer", "handoff", "escalate"]
    category: str
    reply_text: str
    source_reference: str | None = None
    source_quote: str | None = None
    handoff_reason: str | None = None
    session_id: str


def _get_medplum_client(request: Request) -> ReadOnlyMedplumClient:
    client = getattr(request.app.state, "medplum_client", None)
    if client is None:
        client = ReadOnlyMedplumClient()
        request.app.state.medplum_client = client
    return client


@router.post(
    "/discharge-qa",
    response_model=DischargeQAChatResponse,
    summary="Post-Discharge Patient Q&A",
    dependencies=[Depends(require_permission("consultagent", "chat"))],
)
async def discharge_qa_chat(
    body: DischargeQAChatRequest,
    request: Request,
) -> DischargeQAChatResponse:
    patient_id = (body.patient_id or "").strip()
    question = (body.question or "").strip()
    if not patient_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="patient_id is required.",
        )
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="question is required.",
        )

    user = getattr(request.state, "user", {}) or {}
    scoped_patient = str(user.get("patient_id") or "").strip()
    if scoped_patient and scoped_patient != patient_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for the requested patient.",
        )

    session_id = (body.session_id or "").strip() or str(uuid.uuid4())

    # 1. Deterministic emergency check before Medplum/LLM
    is_emergency, _ = detect_deterministic_emergency(question)
    if is_emergency:
        esc = build_escalate_response()
        return DischargeQAChatResponse(
            decision=esc.decision,
            category=esc.category,
            reply_text=esc.reply_text,
            source_reference=esc.source_reference,
            source_quote=esc.source_quote,
            handoff_reason=esc.handoff_reason,
            session_id=session_id,
        )

    # 2. Retrieve patient-specific read-only FHIR context
    medplum_client = _get_medplum_client(request)
    try:
        ctx = await retrieve_patient_discharge_context(medplum_client, patient_id)
    except (MedplumAuthError, MedplumRequestError) as exc:
        logger.warning("Discharge QA Medplum error (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Clinical record service is temporarily unavailable.",
        )
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid patient_id.",
        )

    if not ctx.patient_found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found.",
        )

    if ctx.has_conflict:
        hoff = build_fail_closed_handoff(reason="conflicting")
        return DischargeQAChatResponse(
            decision=hoff.decision,
            category=hoff.category,
            reply_text=hoff.reply_text,
            source_reference=None,
            source_quote=None,
            handoff_reason=hoff.handoff_reason,
            session_id=session_id,
        )

    if ctx.has_active_flag:
        hoff = build_fail_closed_handoff(reason="symptom", category="symptom")
        return DischargeQAChatResponse(
            decision=hoff.decision,
            category=hoff.category,
            reply_text=hoff.reply_text,
            source_reference=None,
            source_quote=None,
            handoff_reason=hoff.handoff_reason,
            session_id=session_id,
        )

    # 3. Instantiate DischargeQAAgent via AgentFactory and execute
    try:
        config = request.app.state.config
        user_id = str(user.get("sub") or patient_id)
        session_manager = request.app.state.session_manager
        session = await session_manager.get_session(
            user_id=user_id,
            session_id=session_id,
            config=config,
        )
        await session.initialize()
        session.context_manager.clear()

        agent = AgentFactory.create(AGENT_NAME, config, session=session)
        agent_req = DischargeQARequest(
            question=question,
            patient_id=patient_id,
            approved_instructions=ctx.approved_instructions,
            clinical_context=ctx.clinical_context,
            patient_language=body.patient_language,
            patient_context=ctx.patient_context,
        )
        result = await agent.answer(agent_req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Discharge QA execution error (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the question.",
        )

    return DischargeQAChatResponse(
        decision=result.decision,
        category=result.category,
        reply_text=result.reply_text,
        source_reference=result.source_reference,
        source_quote=result.source_quote,
        handoff_reason=result.handoff_reason,
        session_id=session_id,
    )

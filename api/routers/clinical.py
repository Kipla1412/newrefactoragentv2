"""Clinical concept extraction routes (AgentType.CLINICAL_EXTRACTION)."""

from __future__ import annotations

import traceback
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from agent.events import AgentType
from api.auth import require_permission
from api.routers.schemas import (
    ClinicalExtractionRequest,
    ClinicalExtractionResponse,
)
from customagents.factory import AgentFactory
from services.clinical_terminology import retrieve_value_set_terminology

router = APIRouter(prefix="/agent")



async def prepare_terminology_session(
    request: Request,
    value_sets_input: list[Any],
    *,
    retriever=None,
):
    """Create an isolated per-request Session and populate retrieved terminology."""
    user_id = request.state.user["sub"]
    config = request.app.state.config

    # One isolated Session per request: a shared session id would let concurrent
    # requests overwrite each other's token, metadata and context.
    request_id = uuid.uuid4().hex
    session = await request.app.state.session_manager.get_session(
        user_id,
        config,
        session_id=request_id,
    )
    session.auth_token = request.state.token
    value_sets = [
        v.model_dump() if hasattr(v, "model_dump") else dict(v)
        for v in value_sets_input
    ]
    session.metadata["value_sets"] = value_sets
    session.metadata["request_id"] = request_id

    # One retrieval call per consultation. Skipped entirely when the request
    # supplied no ValueSets; never fabricated on failure.
    if value_sets:
        fn = retriever or retrieve_value_set_terminology
        terminology = await fn(value_sets, session.auth_token, config, request_id)
        session.metadata["terminology"] = [
            {
                "url": entry.url,
                "title": entry.title,
                "use": entry.use,
                "description": entry.description,
                "status": entry.status,
                "error_kind": entry.error_kind,
                "total": entry.total,
                "concepts": [
                    {"system": c.system, "code": c.code, "display": c.display,
                     "definition": c.definition, "synonyms": c.synonyms}
                    for c in entry.concepts
                ],
            }
            for entry in terminology.value_sets
        ]
    else:
        session.metadata["terminology"] = []

    return config, session


@router.post(
    "/clinical-extraction",
    summary="Clinical Concept Extraction",
    response_model=ClinicalExtractionResponse,
    responses={
        500: {
            "model": dict,
            "description": "Clinical extraction failed"
        }
    },
    dependencies=[
        Depends(
            require_permission(
                "consultagent",
                "chat"
            )
        )
    ]
)
async def generate_clinical_extraction(
    request: Request,
    data: ClinicalExtractionRequest
):
    config, session = await prepare_terminology_session(
        request,
        data.value_sets,
        retriever=retrieve_value_set_terminology,
    )

    try:

        agent = AgentFactory.create(
            AgentType.CLINICAL_EXTRACTION,
            config,
            session
        )

        result = await agent.generate(
            soap_note=data.soap,
            assessment_report=data.assessment
        )

        if not isinstance(result, dict) or "error" in result:
            detail = (
                result.get("error")
                if isinstance(result, dict)
                else "Invalid clinical extraction result"
            )
            raise HTTPException(
                status_code=500,
                detail=str(detail),
            )

        return ClinicalExtractionResponse(
            conditions=result.get("conditions") or [],
            observations=result.get("observations") or [],
            medicationRequests=result.get("medicationRequests") or [],
            serviceRequests=result.get("serviceRequests") or [],
        )

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

"""Personal Health Agent (PHA) orchestrator routes (AgentType.PHA_ORCHESTRATOR)."""

from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from agent.events import AgentType
from api.auth import require_permission
from customagents.factory import AgentFactory
from utils.logging_config import get_logger

logger = get_logger(__name__)

AGENT_NAME = AgentType.PHA_ORCHESTRATOR.value
MAX_MESSAGE_CHARS = 16_000

router = APIRouter(prefix="/agent")

# Per-(user_id, session_id) asyncio locks preventing concurrent mutations on a
# shared Session (ContextManager history, auth_token, and active run state).
_session_locks: dict[str, asyncio.Lock] = {}
_session_locks_guard = asyncio.Lock()


async def _get_session_lock(key: str) -> asyncio.Lock:
    async with _session_locks_guard:
        lock = _session_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _session_locks[key] = lock
        return lock


class PHARequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: str | None = Field(default=None, max_length=128)
    skill: str | None = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def _reject_blank_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message cannot be empty or whitespace only")
        return value


@router.post(
    "/pha",
    summary="Personal Health Agent (Orchestrator)",
    description=(
        "Multi-agent Personal Health Agent coordinating Data Science (local Python, "
        "no Modal), Domain Expert (web search + FHIR MCP), and Health "
        "Coach (user-scoped memory & SMART goals). Streams NDJSON events."
    ),
    dependencies=[Depends(require_permission("consultagent", "chat"))],
)
async def pha_api(req: PHARequest, request: Request):
    user = getattr(request.state, "user", None) or {}
    raw_sub = user.get("sub")
    user_id = raw_sub.strip() if isinstance(raw_sub, str) else ""
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is missing subject (sub) claim",
        )

    config = request.app.state.config
    session_id = req.session_id or str(uuid.uuid4())
    current_token = request.state.token
    session_key = f"{user_id}:{session_id}"
    session_lock = await _get_session_lock(session_key)

    session_manager = request.app.state.session_manager

    async def event_stream():
        async with session_lock:
            session = await session_manager.get_session(
                user_id=user_id,
                session_id=session_id,
                config=config,
            )

            # Parent orchestrator never calls MCP tools directly; only
            # PHADomainExpertAgent's child session initializes MCP using auth_token.
            session.auth_token = current_token
            session.metadata["enable_mcp"] = False
            await session.initialize(enable_mcp=False)

            agent = AgentFactory.create(AgentType.PHA_ORCHESTRATOR, config, session)

            try:
                async for event in agent.run(req.message, skill=req.skill):
                    if await request.is_disconnected():
                        logger.info("PHA client disconnected (session=%s)", session_id)
                        break

                    event_type = (
                        event.type.value
                        if hasattr(event.type, "value")
                        else str(event.type)
                    )

                    event_agent = event.data.get("agent")
                    agent_label = (
                        event_agent.value
                        if hasattr(event_agent, "value")
                        else str(event_agent or AGENT_NAME)
                    )

                    if event_type == "agent_start" and agent_label != AGENT_NAME:
                        yield json.dumps({
                            "type": "specialist_start",
                            "agent": agent_label,
                        }) + "\n"
                    elif event_type == "agent_end" and agent_label != AGENT_NAME:
                        yield json.dumps({
                            "type": "specialist_end",
                            "agent": agent_label,
                            "output": event.data.get("response"),
                        }) + "\n"
                    elif event_type == "text_delta":
                        yield json.dumps({
                            "type": "text_delta",
                            "message": event.data.get("content", ""),
                            "agent": agent_label,
                        }) + "\n"
                    elif event_type == "text_complete":
                        yield json.dumps({
                            "type": "text_complete",
                            "message": event.data.get("content", ""),
                            "agent": agent_label,
                        }) + "\n"
                    elif event_type == "agent_error":
                        yield json.dumps({
                            "type": "error",
                            "message": event.data.get("error", "Unknown error"),
                        }) + "\n"
            except Exception as exc:  # noqa: BLE001 - emit structured NDJSON error
                logger.exception("PHA stream error (session=%s)", session_id)
                yield json.dumps({
                    "type": "error",
                    "message": f"PHA execution error: {exc}",
                }) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"X-Session-ID": session_id},
    )

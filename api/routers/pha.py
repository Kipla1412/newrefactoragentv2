"""Personal Health Agent (PHA) orchestrator routes (AgentType.PHA_ORCHESTRATOR)."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.events import AgentType
from api.auth import require_permission
from customagents.factory import AgentFactory

AGENT_NAME = AgentType.PHA_ORCHESTRATOR.value

router = APIRouter(prefix="/agent")


class PHARequest(BaseModel):
    message: str
    session_id: str | None = None
    skill: str | None = None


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
    config = request.app.state.config
    user_id = request.state.user.get("sub")
    session_id = req.session_id or str(uuid.uuid4())

    session_manager = request.app.state.session_manager
    session = await session_manager.get_session(
        user_id=user_id,
        session_id=session_id,
        config=config,
    )

    current_token = request.state.token
    session.auth_token = current_token

    await session.initialize()
    await session.mcp_manager.initialize(auth_token=current_token)
    session.mcp_manager.register_tools(session.tool_registry)

    agent = AgentFactory.create(AgentType.PHA_ORCHESTRATOR, config, session)

    async def event_stream():
        async for event in agent.run(req.message, skill=req.skill):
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

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"X-Session-ID": session_id},
    )

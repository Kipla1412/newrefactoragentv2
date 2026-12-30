"""Dedicated PHA Health Coach Agent (user-scoped memory & SMART goals)."""

from __future__ import annotations

from agent.events import AgentType
from agent.session import Session
from config.config import Config
from customagents.phaagent.base import PHASpecialistAgent
from customagents.phaagent.phaprompt import PHA_HEALTH_COACH_PROMPT
from skills import SkillRegistry


class PHAHealthCoachAgent(PHASpecialistAgent):
    """Delivers empathetic multi-turn health coaching using ``ScopedUserMemory``."""

    DEFAULT_SKILL = "pha-health-coach"
    DISPLAY_NAME = "PHAHealthCoachAgent"
    MEMORY_AGENT_ID = "pha_health_coach"
    ALLOWED_TOOLS: tuple[str, ...] = ("pha_user_memory",)

    def __init__(
        self,
        config: Config,
        session: Session | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        super().__init__(
            config,
            PHA_HEALTH_COACH_PROMPT,
            AgentType.PHA_HEALTH_COACH,
            session=session,
            skill_registry=skill_registry,
        )
        self.allowed_tool_names = list(self.ALLOWED_TOOLS)
        self.session.metadata["enable_mcp"] = False

    def _prepare_session_tools(self) -> None:
        """Scope tools to ``pha_user_memory`` and lock it to the caller's ``user_id``."""
        self.allowed_tool_names = list(self.ALLOWED_TOOLS)
        self.session.metadata["enable_mcp"] = False
        raw_user_id = self.session.metadata.get("user_id")
        user_id = raw_user_id.strip() if isinstance(raw_user_id, str) else raw_user_id
        self.session.metadata["memory_agent_id"] = self.MEMORY_AGENT_ID
        tool = self.session.tool_registry.get("pha_user_memory")
        if tool is not None and hasattr(tool, "bound_user_id"):
            # Always overwrite (even to None) so a reused session cannot keep
            # a stale user binding.
            tool.bound_user_id = user_id or None

    def _load_user_memory_for_prompt(self) -> str | None:
        """Load only this user's ``pha_health_coach`` notes into the system prompt."""
        raw_user_id = self.session.metadata.get("user_id")
        user_id = raw_user_id.strip() if isinstance(raw_user_id, str) else raw_user_id
        if not user_id:
            return None
        return self.session._load_memory(agent_id=self.MEMORY_AGENT_ID)

"""Dedicated PHA Data Science Agent (local Python analysis, no Modal)."""

from __future__ import annotations

from agent.events import AgentType
from agent.session import Session
from config.config import Config
from customagents.phaagent.base import PHASpecialistAgent
from customagents.phaagent.phaprompt import PHA_DATA_SCIENCE_PROMPT
from skills import SkillRegistry


class PHADataScienceAgent(PHASpecialistAgent):
    """Performs quantitative reasoning over wearable and biomarker time-series."""

    DEFAULT_SKILL = "pha-data-science"
    DISPLAY_NAME = "PHADataScienceAgent"
    ALLOWED_TOOLS: tuple[str, ...] = ("pha_python_analysis",)

    def __init__(
        self,
        config: Config,
        session: Session | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        super().__init__(
            config,
            PHA_DATA_SCIENCE_PROMPT,
            AgentType.PHA_DATA_SCIENCE,
            session=session,
            skill_registry=skill_registry,
        )
        self.allowed_tool_names = list(self.ALLOWED_TOOLS)
        self.session.metadata["enable_mcp"] = False

    def _prepare_session_tools(self) -> None:
        self.allowed_tool_names = list(self.ALLOWED_TOOLS)
        self.session.metadata["enable_mcp"] = False

"""Dedicated PHA Domain Expert Agent (web search + runtime FHIR MCP)."""

from __future__ import annotations

from agent.events import AgentType
from agent.session import Session
from config.config import Config
from customagents.phaagent.base import PHASpecialistAgent
from customagents.phaagent.phaprompt import PHA_DOMAIN_EXPERT_PROMPT
from skills import SkillRegistry


class PHADomainExpertAgent(PHASpecialistAgent):
    """Provides evidence-grounded medical and scientific reasoning."""

    DEFAULT_SKILL = "pha-domain-expert"
    DISPLAY_NAME = "PHADomainExpertAgent"
    STATIC_TOOLS: frozenset[str] = frozenset({"web_search"})
    MCP_TOOL_PREFIXES: tuple[str, ...] = ("fhir__",)

    def __init__(
        self,
        config: Config,
        session: Session | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        super().__init__(
            config,
            PHA_DOMAIN_EXPERT_PROMPT,
            AgentType.PHA_DOMAIN_EXPERT,
            session=session,
            skill_registry=skill_registry,
        )
        self.session.metadata["enable_mcp"] = True

    def _prepare_session_tools(self) -> None:
        """Strictly scope tools to clinical knowledge sources + runtime ``fhir__*`` MCP tools."""
        self.allowed_tool_names = [
            tool.name
            for tool in self.session.tool_registry.get_tools()
            if tool.name in self.STATIC_TOOLS
            or tool.name.startswith(self.MCP_TOOL_PREFIXES)
        ]

"""Shared base class for dedicated PHA specialist agents (Template Method / LSP).

Keeps the session initialization, scoped skill activation, MLflow lifecycle, and
``_agentic_loop()`` execution in one place so each specialist class only defines
its own identity, prompt, default skill, and tool-scoping hook.
"""

from __future__ import annotations

from typing import AsyncGenerator

from agent.agent import Agent
from agent.events import AgentEvent, AgentType
from agent.session import Session
from config.config import Config
from prompts.system import get_system_prompt
from skills import SkillRegistry
from utils.logging_config import get_logger

logger = get_logger(__name__)


class PHASpecialistAgent(Agent):
    """Base class shared by Data Science, Domain Expert, and Health Coach agents."""

    DEFAULT_SKILL: str
    DISPLAY_NAME: str

    def __init__(
        self,
        config: Config,
        system_prompt: str,
        agent_type: AgentType,
        session: Session | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        super().__init__(
            config,
            system_prompt,
            agent_type,
            skill_registry=skill_registry,
        )
        if session:
            self.session = session
        self.default_skill = self.DEFAULT_SKILL

    def _prepare_session_tools(self) -> None:
        """Override in subclasses to bind or scope tools once session is initialized."""

    def _load_user_memory_for_prompt(self) -> str | None:
        """Override in subclasses that inject agent-scoped user notes into the prompt."""
        return None

    async def run(
        self, message: str = "", skill: str | None = None
    ) -> AsyncGenerator[AgentEvent, None]:
        """Run one specialist turn with scoped skill activation and MLflow run."""
        if not self.session.context_manager:
            await self.session.initialize()

        self._prepare_session_tools()
        self.session.agent_name = self.configured_agent_name or self.DISPLAY_NAME

        self.session.context_manager.set_system_prompt(
            get_system_prompt(
                config=self.config,
                role_prompt=self.system_prompt,
                user_memory=self._load_user_memory_for_prompt(),
            )
        )
        if message:
            self.session.context_manager.add_user_message(message)

        self.session.start_mlflow_run(message or self.session.agent_name)

        try:
            with self.use_skill(self.active_skill(skill)):
                async for event in self._agentic_loop():
                    if hasattr(event, "data") and event.data.get("agent") is None:
                        event.data["agent"] = self.agent_type
                    yield event
        except Exception as exc:  # noqa: BLE001 - stream error cleanly
            logger.exception("%s run failed", self.session.agent_name)
            yield AgentEvent.agent_error(error=f"{self.session.agent_name} error: {exc}")
        finally:
            self.session.end_mlflow_run()

    async def __aenter__(self):
        if not self.session.context_manager:
            await self.session.initialize()
        self._prepare_session_tools()
        return self

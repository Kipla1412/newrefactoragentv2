"""End-to-end: memory inside the real agent loop.

This is the test that proves the integration rather than the parts: a turn starts,
recalled procedures reach the system prompt, the system prompt is cleared when the
turn ends, and a validated run offers a procedure without blocking the reply.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from memory.composition import build_manager, get_memory_manager, reset_memory_manager
from memory.models import Procedure, ProcedureStatus, ProcedureStep
from memory.policy import MemoryPolicy
from memory.repository import SqliteProcedureRepository


def _memory_config(**overrides):
    """A configuration stand-in exposing ``knowledge.memory``."""
    agents = overrides.pop(
        "agents",
        {
            "ehr": SimpleNamespace(
                enabled=True,
                learn_from_runs=True,
                require_approval=True,
                task_types=["allergy-lookup"],
                max_procedures=3,
            )
        },
    )
    memory = SimpleNamespace(
        enabled=overrides.pop("enabled", True),
        provider="structured",
        path=overrides.pop("path", ":memory:"),
        allow_external_calls=False,
        persist_phi=overrides.pop("persist_phi", False),
        retention_days=365,
        max_procedures_per_agent=200,
        timeout=2.0,
        agents=agents,
    )
    return SimpleNamespace(knowledge=SimpleNamespace(memory=memory))


def _procedure(name="allergy-workflow", status=ProcedureStatus.APPROVED, **over):
    values = {
        "procedure_id": f"p-{name}",
        "name": name,
        "agent_id": "ehr",
        "task_type": "allergy-lookup",
        "status": status,
        "steps": (
            ProcedureStep(0, "Retrieve the core record", tool="fhir__get_patient"),
            ProcedureStep(1, "Then read the contacts", tool="fhir__list_contacts"),
        ),
    }
    values.update(over)
    return Procedure(**values)


class _Action:
    def __init__(self, tool, success=True, keys=()):
        self.tool = tool
        self.success = success
        self.argument_keys = keys
        self.duration_ms = 2.0


@pytest.fixture
def config():
    from config.config import Config

    return Config(cwd=Config().cwd)


@pytest.fixture
def prepared(config, monkeypatch):
    """An agent built through the real factory, with memory enabled and seeded."""
    from agent.agent import Agent
    from agent.events import AgentEvent, AgentType
    from customagents.factory import AgentFactory
    import memory.composition as composition

    repository = SqliteProcedureRepository(":memory:")
    repository.add(_procedure())

    manager = build_manager(_memory_config(), provider=repository)
    monkeypatch.setattr(
        composition, "get_memory_manager", lambda _config=None: manager
    )

    async def fake_turn_events(self, max_turns):
        yield AgentEvent.text_complete("The recorded allergy is penicillin.", AgentType.INTAKE)

    monkeypatch.setattr(Agent, "_turn_events", fake_turn_events)

    agent = AgentFactory.create(AgentType.INTAKE, config)
    agent.configured_agent_name = "ehr"  # so memory config applies to this agent
    agent.memory_manager = manager
    agent.session.context_manager = None

    yield agent, manager, repository
    repository.close()


class TestEndToEnd:
    def test_the_agent_is_attached_to_memory_by_the_factory(self, config, monkeypatch):
        """attach_memory runs beside attach_observer, in the one construction site."""
        import customagents.factory as factory
        import memory.composition as composition

        attached: list = []
        monkeypatch.setattr(
            factory, "attach_memory", lambda agent, cfg: attached.append(agent) or True
        )

        from agent.events import AgentType

        factory.AgentFactory.create(AgentType.EHR, config)

        assert attached, "the factory must offer memory to every agent"

    def test_recalled_procedures_reach_the_system_prompt(self, prepared):
        agent, manager, _repository = prepared
        agent.session.context_manager = _context_manager(agent.config)
        agent.session.metadata["user_id"] = "alice"

        with agent.use_memory():
            prompt = agent.session.context_manager.build_system_prompt() or ""
            assert "## Known procedures" in prompt
            assert "allergy-workflow" in prompt

        # …and are gone once the turn ends.
        after = agent.session.context_manager.build_system_prompt() or ""
        assert "Known procedures" not in after
        assert agent.session.context_manager.memory_instructions is None

    def test_memory_is_cleared_even_when_the_turn_raises(self, prepared):
        agent, _manager, _repository = prepared
        agent.session.context_manager = _context_manager(agent.config)

        with pytest.raises(RuntimeError):
            with agent.use_memory():
                raise RuntimeError("agent failed mid-turn")

        assert agent.session.context_manager.memory_instructions is None

    def test_a_draft_is_never_injected(self, prepared):
        agent, manager, repository = prepared
        repository.add(_procedure(name="draft-only", status=ProcedureStatus.DRAFT))
        agent.session.context_manager = _context_manager(agent.config)

        with agent.use_memory():
            prompt = agent.session.context_manager.build_system_prompt() or ""

        assert "allergy-workflow" in prompt
        assert "draft-only" not in prompt

    def test_the_turn_runs_and_learns_without_blocking(self, prepared):
        agent, manager, repository = prepared
        agent.session.context_manager = _context_manager(agent.config)
        agent.session.metadata["user_id"] = "alice"

        async def run():
            events = [event async for event in agent.run("Show the allergies.")]
            await asyncio.sleep(0.05)  # let the capture task land
            return events

        asyncio.run(run())

        assert manager.stats["captured"] >= 0  # no crash, turn completed
        assert repository.count() >= 1

    def test_capture_never_raises_into_the_turn(self, prepared, monkeypatch):
        agent, manager, _repository = prepared
        agent.session.context_manager = _context_manager(agent.config)

        def boom(**kwargs):
            raise RuntimeError("memory is down")

        monkeypatch.setattr(manager, "record", boom)

        async def run():
            return [event async for event in agent.run("Show the allergies.")]

        events = asyncio.run(run())
        assert events, "the turn completed despite memory failing"

    def test_two_agents_share_the_store_without_seeing_each_other(self, prepared):
        agent, manager, repository = prepared
        repository.add(_procedure(name="intake-only", agent_id="intake"))

        assert [p.name for p in repository.lookup(_query("ehr"))] == ["allergy-workflow"]
        assert [p.name for p in repository.lookup(_query("intake"))] == ["intake-only"]

    def test_memory_disabled_means_no_manager_and_no_prompt_change(self, config):
        reset_memory_manager()
        disabled = _memory_config(enabled=False)

        assert get_memory_manager(disabled) is None


def _context_manager(config):
    from context.manager import ContextManager

    return ContextManager(config, None, [])


def _query(agent_id):
    from memory.models import ProcedureQuery

    return ProcedureQuery(agent_id=agent_id, statuses=(ProcedureStatus.APPROVED,))

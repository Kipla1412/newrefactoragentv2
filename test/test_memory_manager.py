"""MemoryManager and MemoryInjector.

The manager is exercised with a stub provider, so these tests cover the behaviour
the manager owns — async lifecycle, policy gating, failure isolation — rather than
SQL.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from memory.extractor import ProcedureExtractor
from memory.injector import MemoryInjector
from memory.manager import MemoryManager, Recall
from memory.models import (
    Candidate,
    Procedure,
    ProcedureQuery,
    ProcedureStatus,
    ProcedureStep,
)
from memory.policy import MemoryPolicy


class _Action:
    def __init__(self, tool: str, success: bool = True, keys=()):
        self.tool = tool
        self.success = success
        self.argument_keys = keys
        self.duration_ms = 1.0


def _steps(*tools: str) -> tuple[ProcedureStep, ...]:
    return tuple(
        ProcedureStep(ordinal=i, action=f"Call {tool}", tool=tool)
        for i, tool in enumerate(tools)
    )


def _procedure(name="allergy-workflow", status=ProcedureStatus.APPROVED, **overrides):
    values = {
        "procedure_id": f"p-{name}",
        "name": name,
        "agent_id": "ehr",
        "task_type": "allergy-lookup",
        "status": status,
        "steps": _steps("fhir__a", "fhir__b"),
    }
    values.update(overrides)
    return Procedure(**values)


def _config(agents=None, *, enabled=True, persist_phi=False):
    if agents is None:
        agents = {
            "ehr": SimpleNamespace(
                enabled=True,
                learn_from_runs=True,
                require_approval=True,
                task_types=["x"],
            ),
            "intake": SimpleNamespace(
                enabled=True, learn_from_runs=False, require_approval=True, task_types=[]
            ),
        }
    memory = SimpleNamespace(
        enabled=enabled,
        persist_phi=persist_phi,
        agents=agents,
        retention_days=30,
        max_procedures_per_agent=10,
    )
    return SimpleNamespace(knowledge=SimpleNamespace(memory=memory))


class _StubProvider:
    """In-memory provider that can be made to fail."""

    def __init__(self, procedures=(), raises=None):
        self.procedures = list(procedures)
        self.raises = raises
        self.added: list[Procedure] = []

    def lookup(self, query: ProcedureQuery):
        if self.raises:
            raise self.raises
        return [
            p
            for p in self.procedures
            if p.agent_id == query.agent_id and p.status in query.statuses
        ][: query.limit]

    def add_candidate(self, candidate: Candidate, *, status=ProcedureStatus.DRAFT):
        if self.raises:
            raise self.raises
        procedure = candidate.to_procedure(f"new-{len(self.added)}")
        procedure = procedure.with_status(status)
        self.added.append(procedure)
        return procedure

    def add(self, procedure):
        self.added.append(procedure)
        return procedure.procedure_id

    def get(self, procedure_id):
        return next((p for p in self.added if p.procedure_id == procedure_id), None)

    def update(self, procedure_id, **changes):
        raise NotImplementedError

    def approve(self, procedure_id, approver):
        raise NotImplementedError

    def delete(self, procedure_id):
        return True

    def delete_scope(self, agent_id, user_id=None):
        return 0

    def names(self):
        return [p.name for p in self.procedures]


def _manager(provider=None, config=None, **kwargs) -> MemoryManager:
    config = config or _config()
    return MemoryManager(
        provider=provider or _StubProvider(),
        policy=MemoryPolicy(config),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------


class TestRecall:
    def test_recall_renders_approved_procedures(self):
        manager = _manager(_StubProvider([_procedure()]))

        recall = manager.recall(agent_id="ehr")

        assert recall.injected is True
        assert "allergy-workflow" in recall.text
        assert len(recall.procedures) == 1

    def test_recall_is_empty_when_nothing_matches(self):
        recall = _manager(_StubProvider([])).recall(agent_id="ehr")

        assert recall.injected is False
        assert recall.reason

    def test_recall_is_empty_when_memory_is_disabled(self):
        manager = _manager(config=_config(enabled=False))

        assert manager.recall(agent_id="ehr").injected is False

    def test_recall_is_empty_for_a_disabled_agent(self):
        manager = _manager(_StubProvider([_procedure()]), config=_config(agents={}))

        recall = manager.recall(agent_id="ehr")

        assert recall.injected is False
        assert "not enabled" in recall.reason

    def test_recall_never_raises_when_the_store_fails(self):
        manager = _manager(_StubProvider(raises=RuntimeError("db down")))

        recall = manager.recall(agent_id="ehr")

        assert recall.injected is False
        assert "failed" in recall.reason
        assert manager.stats["failed"] == 1

    def test_recall_skips_a_procedure_policy_refuses(self):
        phi = _procedure(name="patient_id-workflow")
        manager = _manager(_StubProvider([phi]))

        assert manager.recall(agent_id="ehr").injected is False

    def test_recall_includes_the_users_own_procedures_only(self):
        """The provider enforces it; the manager must ask for the right user."""
        class _Recording(_StubProvider):
            def __init__(self):
                super().__init__([_procedure()])
                self.queries: list[ProcedureQuery] = []

            def lookup(self, query):
                self.queries.append(query)
                return super().lookup(query)

        provider = _Recording()
        _manager(provider).recall(agent_id="ehr", user_id="alice", task_type="x")

        assert provider.queries[0].user_id == "alice"
        assert provider.queries[0].task_type == "x"

    def test_stats_are_reported(self):
        manager = _manager(_StubProvider([_procedure()]))
        manager.recall(agent_id="ehr")

        assert manager.stats["recalled"] == 1


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


class TestCapture:
    def test_record_now_stores_a_draft_when_approval_is_required(self):
        provider = _StubProvider()
        manager = _manager(provider)

        stored = manager.record_now(
            agent_id="ehr",
            actions=[_Action("a"), _Action("b")],
            task_type="allergy-lookup",
        )

        assert stored is not None
        assert stored.status is ProcedureStatus.DRAFT
        assert len(provider.added) == 1

    def test_record_now_approves_when_approval_is_not_required(self):
        config = _config(
            agents={
                "ehr": SimpleNamespace(
                    enabled=True,
                    learn_from_runs=True,
                    require_approval=False,
                    task_types=[],
                )
            }
        )
        manager = _manager(_StubProvider(), config=config)

        stored = manager.record_now(
            agent_id="ehr", actions=[_Action("a"), _Action("b")], task_type="t"
        )

        assert stored.status is ProcedureStatus.APPROVED

    def test_an_unqualified_run_stores_nothing(self):
        provider = _StubProvider()
        manager = _manager(provider)

        stored = manager.record_now(
            agent_id="ehr", actions=[_Action("a")], task_type="t"
        )

        assert stored is None
        assert provider.added == []

    def test_a_failed_run_is_not_learned(self):
        manager = _manager(_StubProvider())

        assert (
            manager.record_now(
                agent_id="ehr",
                actions=[_Action("a"), _Action("b", success=False)],
                task_type="t",
            )
            is None
        )

    def test_an_agent_that_does_not_learn_stores_nothing(self):
        manager = _manager(_StubProvider())

        assert (
            manager.record_now(
                agent_id="intake", actions=[_Action("a"), _Action("b")], task_type="t"
            )
            is None
        )

    def test_phi_candidates_are_refused_and_counted(self):
        manager = _manager(_StubProvider())

        stored = manager.record_now(
            agent_id="ehr",
            actions=[_Action("a", keys=("mrn",)), _Action("b", keys=("phone",))],
            task_type="t",
        )

        assert stored is None
        assert manager.stats["refused"] == 1

    def test_record_schedules_without_awaiting(self):
        async def scenario():
            manager = _manager()
            began = time.perf_counter()
            scheduled = manager.record(
                agent_id="ehr",
                actions=[_Action("a"), _Action("b")],
                task_type="t",
                source_id="run-1",
            )
            elapsed = time.perf_counter() - began
            await manager.drain(timeout=2)
            return scheduled, elapsed, manager.stats

        scheduled, elapsed, stats = asyncio.run(scenario())

        assert scheduled is True
        assert elapsed < 0.05, "record() must not block the turn"
        assert stats["captured"] == 1

    def test_record_is_deduplicated_by_source_id(self):
        async def scenario():
            manager = _manager()
            for _ in range(3):
                manager.record(
                    agent_id="ehr",
                    actions=[_Action("a"), _Action("b")],
                    task_type="t",
                    source_id="same-run",
                )
            await manager.drain(timeout=2)
            return manager.stats

        assert asyncio.run(scenario())["captured"] == 1

    def test_record_outside_an_event_loop_is_ignored(self):
        manager = _manager()

        assert (
            manager.record(
                agent_id="ehr", actions=[_Action("a"), _Action("b")], task_type="t"
            )
            is False
        )

    def test_a_failing_store_does_not_escape(self):
        async def scenario():
            manager = _manager(_StubProvider(raises=RuntimeError("db down")))
            manager.record(
                agent_id="ehr", actions=[_Action("a"), _Action("b")], task_type="t"
            )
            await manager.drain(timeout=2)
            return manager.stats

        stats = asyncio.run(scenario())

        assert stats["failed"] == 1
        assert stats["captured"] == 0

    def test_drain_reports_pending_work(self):
        async def scenario():
            manager = _manager()
            manager.record(
                agent_id="ehr", actions=[_Action("a"), _Action("b")], task_type="t"
            )
            assert manager.pending == 1
            await manager.drain(timeout=2)
            return manager.pending

        assert asyncio.run(scenario()) == 0

    def test_drain_with_nothing_pending_is_immediate(self):
        asyncio.run(_manager().drain(timeout=1))


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------


class TestInjector:
    def test_a_single_procedure_renders(self):
        text = MemoryInjector().render([_procedure()])

        assert text.startswith("## Known procedures")
        assert "### allergy-workflow (task: allergy-lookup)" in text

    def test_nothing_injectable_renders_none(self):
        assert MemoryInjector().render([]) is None
        assert MemoryInjector().render([_procedure(status=ProcedureStatus.DRAFT)]) is None
        assert MemoryInjector().render([_procedure(steps=())]) is None

    def test_it_respects_the_procedure_cap(self):
        procedures = [_procedure(name=f"p-{i}") for i in range(5)]

        text = MemoryInjector(max_procedures=2).render(procedures)

        assert text.count("### ") == 2

    def test_it_truncates_a_long_step_list(self):
        long_procedure = _procedure(steps=_steps(*(f"t{i}" for i in range(12))))

        text = MemoryInjector(max_steps_per_procedure=3).render([long_procedure])

        assert "9 further step(s)" in text

    def test_the_header_is_configurable(self):
        text = MemoryInjector(header="## Playbook").render([_procedure()])

        assert text.startswith("## Playbook")

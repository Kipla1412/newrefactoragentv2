"""Procedural memory: models, storage, isolation and lifecycle.

The repository is exercised directly, against a real SQLite database, because the
guarantees that matter here are storage-level: a user's procedures must be
invisible to another user, and an update must never destroy the previous version.
"""

from __future__ import annotations

import sqlite3

import pytest

from memory.errors import MemoryConflictError, ProcedureNotFoundError
from memory.models import (
    Candidate,
    Decision,
    MemoryScope,
    Procedure,
    ProcedureQuery,
    ProcedureStatus,
    ProcedureStep,
    utc_now,
)
from memory.provider import MemoryProvider
from memory.repository import SqliteProcedureRepository


def _steps(*tools: str) -> tuple[ProcedureStep, ...]:
    return tuple(
        ProcedureStep(ordinal=index, action=f"Call {tool}", tool=tool)
        for index, tool in enumerate(tools)
    )


def _procedure(
    *,
    procedure_id: str = "p-1",
    name: str = "allergy-lookup",
    agent_id: str = "ehr",
    user_id: str | None = None,
    task_type: str = "allergy-lookup",
    status: ProcedureStatus = ProcedureStatus.DRAFT,
    version: int = 1,
) -> Procedure:
    return Procedure(
        procedure_id=procedure_id,
        name=name,
        agent_id=agent_id,
        user_id=user_id,
        task_type=task_type,
        status=status,
        version=version,
        steps=_steps("fhir__get_patient_core_by_id", "fhir__list_patient_contacts"),
    )


@pytest.fixture
def repo():
    repository = SqliteProcedureRepository(":memory:")
    yield repository
    repository.close()


# ---------------------------------------------------------------------------
# Model behaviour
# ---------------------------------------------------------------------------


class TestModels:
    def test_scope_distinguishes_shared_and_user_memory(self):
        assert _procedure().scope is MemoryScope.AGENT
        assert _procedure(user_id="user-1").scope is MemoryScope.USER

    def test_only_approved_procedures_are_injectable(self):
        assert _procedure().is_injectable is False
        approved = _procedure(status=ProcedureStatus.APPROVED)
        assert approved.is_injectable is True

    def test_a_query_requires_an_agent(self):
        with pytest.raises(ValueError, match="agent_id"):
            ProcedureQuery(agent_id="")

    def test_a_query_rejects_a_non_positive_limit(self):
        with pytest.raises(ValueError, match="limit"):
            ProcedureQuery(agent_id="ehr", limit=0)

    def test_steps_round_trip_through_dict(self):
        step = ProcedureStep(0, "Ask for the patient id", tool="fhir__x", notes="n")

        assert ProcedureStep.from_dict(step.to_dict()) == step

    def test_describe_renders_numbered_steps(self):
        text = _procedure().describe()

        assert "### allergy-lookup" in text
        assert "1. Call fhir__get_patient_core_by_id (tool: fhir__get_patient_core_by_id)" in text

    def test_a_decision_is_falsy_when_refused(self):
        assert bool(Decision(True)) is True
        assert bool(Decision(False, "phi")) is False

    def test_with_status_stamps_the_update(self):
        before = _procedure()
        after = before.with_status(ProcedureStatus.APPROVED, approved_by="me")

        assert after.status is ProcedureStatus.APPROVED
        assert after.approved_by == "me"
        assert before.status is ProcedureStatus.DRAFT, "the original is untouched"


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


class TestCrud:
    def test_add_then_get(self, repo):
        assert isinstance(repo, MemoryProvider)  # structural conformance

        repo.add(_procedure())

        assert repo.get("p-1").name == "allergy-lookup"
        assert repo.count() == 1

    def test_get_unknown_returns_none(self, repo):
        assert repo.get("nope") is None

    def test_the_same_name_and_version_cannot_be_added_twice(self, repo):
        repo.add(_procedure())

        with pytest.raises(MemoryConflictError):
            repo.add(_procedure(procedure_id="p-2"))

    def test_names_lists_distinct_names(self, repo):
        repo.add(_procedure(name="a"))
        repo.add(_procedure(name="b", procedure_id="p-2"))

        assert repo.names() == ["a", "b"]

    def test_delete_reports_whether_anything_went(self, repo):
        repo.add(_procedure())

        assert repo.delete("p-1") is True
        assert repo.delete("p-1") is False
        assert repo.count() == 0

    def test_approve_makes_a_draft_injectable(self, repo):
        repo.add(_procedure())

        approved = repo.approve("p-1", "dr.smith")

        assert approved.status is ProcedureStatus.APPROVED
        assert approved.approved_by == "dr.smith"
        assert repo.get("p-1").status is ProcedureStatus.APPROVED

    def test_approving_an_unknown_procedure_raises(self, repo):
        with pytest.raises(ProcedureNotFoundError):
            repo.approve("nope", "me")


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


class TestLookup:
    def test_only_approved_procedures_are_returned_by_default(self, repo):
        repo.add(_procedure())
        repo.add(
            _procedure(
                procedure_id="p-2",
                name="approved-one",
                status=ProcedureStatus.APPROVED,
            )
        )

        found = repo.lookup(ProcedureQuery(agent_id="ehr"))

        assert [p.name for p in found] == ["approved-one"]

    def test_drafts_are_visible_when_asked_for(self, repo):
        repo.add(_procedure())

        found = repo.lookup(
            ProcedureQuery(agent_id="ehr", statuses=(ProcedureStatus.DRAFT,))
        )

        assert [p.name for p in found] == ["allergy-lookup"]

    def test_task_type_narrows_the_result(self, repo):
        repo.add(
            _procedure(
                procedure_id="p-1", name="a", status=ProcedureStatus.APPROVED
            )
        )
        repo.add(
            _procedure(
                procedure_id="p-2",
                name="b",
                task_type="medication",
                status=ProcedureStatus.APPROVED,
            )
        )

        found = repo.lookup(ProcedureQuery(agent_id="ehr", task_type="medication"))

        assert [p.name for p in found] == ["b"]

    def test_limit_is_respected(self, repo):
        for index in range(5):
            repo.add(
                _procedure(
                    procedure_id=f"p-{index}",
                    name=f"proc-{index}",
                    status=ProcedureStatus.APPROVED,
                )
            )

        assert len(repo.lookup(ProcedureQuery(agent_id="ehr", limit=2))) == 2

    def test_newest_version_first(self, repo):
        repo.add(_procedure(status=ProcedureStatus.APPROVED))
        newer = repo.update("p-1", steps=_steps("a", "b"))
        repo.approve(newer.procedure_id, "me")

        found = repo.lookup(ProcedureQuery(agent_id="ehr"))

        assert found[0].version == 2


# ---------------------------------------------------------------------------
# Isolation — the guarantee that matters most
# ---------------------------------------------------------------------------


class TestIsolation:
    def test_another_users_procedures_are_never_returned(self, repo):
        repo.add(
            _procedure(
                procedure_id="alice",
                name="alice-proc",
                user_id="alice",
                status=ProcedureStatus.APPROVED,
            )
        )
        repo.add(
            _procedure(
                procedure_id="bob",
                name="bob-proc",
                user_id="bob",
                status=ProcedureStatus.APPROVED,
            )
        )

        found = repo.lookup(ProcedureQuery(agent_id="ehr", user_id="alice"))

        assert [p.name for p in found] == ["alice-proc"]

    def test_shared_agent_knowledge_is_visible_to_every_user(self, repo):
        repo.add(_procedure(status=ProcedureStatus.APPROVED))  # user_id=None
        repo.add(
            _procedure(
                procedure_id="alice",
                name="alice-proc",
                user_id="alice",
                status=ProcedureStatus.APPROVED,
            )
        )

        found = repo.lookup(ProcedureQuery(agent_id="ehr", user_id="bob"))

        assert [p.name for p in found] == ["allergy-lookup"]

    def test_users_are_isolated_at_the_sql_level(self, repo):
        """The predicate lives in the query, so no caller can bypass it."""
        repo.add(
            _procedure(
                procedure_id="alice",
                name="alice-proc",
                user_id="alice",
                status=ProcedureStatus.APPROVED,
            )
        )

        rows = repo._connection.execute(
            "SELECT name FROM procedures WHERE user_id = 'alice'"
        ).fetchall()
        assert len(rows) == 1, "the row exists"

        assert repo.lookup(ProcedureQuery(agent_id="ehr", user_id="bob")) == []

    def test_agents_are_isolated_from_each_other(self, repo):
        repo.add(_procedure(agent_id="ehr", status=ProcedureStatus.APPROVED))
        repo.add(
            _procedure(
                procedure_id="p-intake",
                name="intake-proc",
                agent_id="intake",
                status=ProcedureStatus.APPROVED,
            )
        )

        assert [p.agent_id for p in repo.lookup(ProcedureQuery(agent_id="ehr"))] == ["ehr"]
        assert [p.agent_id for p in repo.lookup(ProcedureQuery(agent_id="intake"))] == [
            "intake"
        ]

    def test_deleting_an_agent_scope_keeps_users_memory(self, repo):
        repo.add(_procedure(name="shared", procedure_id="p-1"))
        repo.add(
            _procedure(procedure_id="p-2", name="user-owned", user_id="alice")
        )

        removed = repo.delete_scope("ehr")

        assert removed == 1
        assert repo.get("p-2") is not None, "a user's memory must survive"

    def test_deleting_a_user_scope_keeps_shared_knowledge(self, repo):
        repo.add(_procedure(name="shared", procedure_id="p-1"))
        repo.add(
            _procedure(procedure_id="p-2", name="user-owned", user_id="alice")
        )

        assert repo.delete_scope("ehr", user_id="alice") == 1
        assert repo.get("p-1") is not None


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------


class TestVersioning:
    def test_update_appends_a_version_rather_than_overwriting(self, repo):
        repo.add(_procedure())

        updated = repo.update("p-1", steps=_steps("a", "b", "c"))

        assert updated.version == 2
        assert updated.procedure_id != "p-1"
        assert repo.get("p-1") is not None, "the old version is kept for audit"
        assert repo.count() == 2

    def test_the_previous_version_is_retired(self, repo):
        repo.add(_procedure())
        repo.update("p-1", steps=_steps("a", "b"))

        assert repo.get("p-1").status is ProcedureStatus.RETIRED

    def test_a_new_version_must_be_re_approved(self, repo):
        """Editing an approved procedure must not keep its approval."""
        repo.add(_procedure())
        repo.approve("p-1", "dr.smith")

        updated = repo.update("p-1", steps=_steps("a", "b"))

        assert updated.status is ProcedureStatus.DRAFT

    def test_history_is_readable(self, repo):
        repo.add(_procedure())
        repo.update("p-1", steps=_steps("a", "b"))
        newest = repo.lookup(
            ProcedureQuery(agent_id="ehr", statuses=(ProcedureStatus.DRAFT,))
        )[0]
        repo.update(newest.procedure_id, steps=_steps("a", "b", "c"))

        versions = repo.versions("ehr", "allergy-lookup")

        assert [v.version for v in versions] == [3, 2, 1]

    def test_updating_an_unknown_procedure_raises(self, repo):
        with pytest.raises(ProcedureNotFoundError):
            repo.update("nope", steps=())

    def test_update_accepts_plain_step_dicts(self, repo):
        repo.add(_procedure())

        updated = repo.update("p-1", steps=[{"ordinal": 0, "action": "Do it"}])

        assert updated.steps[0].action == "Do it"


class TestCandidateStorage:
    def test_a_candidate_is_stored_as_a_draft(self, repo):
        candidate = Candidate(
            name="contact-lookup",
            agent_id="ehr",
            task_type="contact-lookup",
            steps=_steps("a", "b"),
        )

        stored = repo.add_candidate(candidate)

        assert stored.status is ProcedureStatus.DRAFT
        assert repo.get(stored.procedure_id) is not None

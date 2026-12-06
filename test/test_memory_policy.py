"""Memory policy: eligibility, privacy and retention.

The defaults are closed, because this is a healthcare framework: memory is off
unless an agent enables it, and anything that looks like patient data is refused
unless an operator explicitly opts in.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from memory.extractor import ProcedureExtractor
from memory.models import Candidate, Procedure, ProcedureStatus, ProcedureStep
from memory.policy import MemoryPolicy


class _Action:
    """Stand-in for evaluation.core.actions.ActionRecord."""

    def __init__(
        self, tool: str, success: bool = True, keys=("patient_id",), duration=1.0
    ):
        self.tool = tool
        self.success = success
        self.argument_keys = keys
        self.duration_ms = duration


def _config(
    *,
    enabled: bool = True,
    persist_phi: bool = False,
    agents: dict | None = None,
):
    agents = agents or {
        "ehr": SimpleNamespace(
            enabled=True,
            learn_from_runs=True,
            require_approval=True,
            task_types=["allergy-lookup"],
        ),
        "intake": SimpleNamespace(
            enabled=True,
            learn_from_runs=False,
            require_approval=True,
            task_types=["summary"],
        ),
        "voice": SimpleNamespace(
            enabled=False, learn_from_runs=False, require_approval=True, task_types=[]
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


def _candidate(**overrides) -> Candidate:
    values = {
        "name": "allergy-lookup-workflow",
        "agent_id": "ehr",
        "task_type": "allergy-lookup",
        "steps": (
            ProcedureStep(0, "Call the core patient tool", tool="fhir__get_patient"),
            ProcedureStep(1, "Call the contact tool", tool="fhir__list_contacts"),
        ),
    }
    values.update(overrides)
    return Candidate(**values)


class TestConfiguration:
    def test_memory_is_off_by_default(self):
        assert MemoryPolicy(SimpleNamespace()).enabled is False

    def test_an_agent_can_be_disabled_while_the_layer_is_on(self):
        policy = MemoryPolicy(_config())

        assert policy.enabled is True
        assert policy.agent_enabled("ehr") is True
        assert policy.agent_enabled("voice") is False

    def test_learning_is_per_agent(self):
        policy = MemoryPolicy(_config())

        assert policy.learns_from_runs("ehr") is True
        assert policy.learns_from_runs("intake") is False

    def test_task_types_are_read(self):
        assert MemoryPolicy(_config()).task_types("ehr") == ("allergy-lookup",)

    def test_retention_values_are_read(self):
        policy = MemoryPolicy(_config())

        assert policy.retention_days() == 30
        assert policy.max_procedures() == 10


class TestWriteEligibility:
    def test_the_layer_being_off_blocks_every_write(self):
        decision = MemoryPolicy(_config(enabled=False)).permits_write(
            "ehr", _candidate()
        )

        assert decision.allowed is False
        assert "disabled" in decision.reason

    def test_a_disabled_agent_blocks_its_own_writes(self):
        decision = MemoryPolicy(_config()).permits_write("voice", _candidate(agent_id="voice"))

        assert decision.allowed is False
        assert "voice" in decision.reason

    def test_an_agent_that_does_not_learn_is_refused(self):
        decision = MemoryPolicy(_config()).permits_write(
            "intake", _candidate(agent_id="intake", task_type="summary")
        )

        assert decision.allowed is False
        assert "learn" in decision.reason

    def test_an_empty_procedure_is_refused(self):
        decision = MemoryPolicy(_config()).permits_write("ehr", _candidate(steps=()))

        assert decision.allowed is False
        assert "step" in decision.reason

    def test_a_clean_candidate_is_allowed(self):
        candidate = _candidate(
            steps=(
                ProcedureStep(0, "Retrieve the record", tool="fhir__get_patient"),
                ProcedureStep(1, "Summarise it", tool="fhir__list_contacts"),
            )
        )

        decision = MemoryPolicy(_config()).permits_write("ehr", candidate)

        assert decision.allowed is True

    def test_a_candidate_for_another_agent_is_refused(self):
        decision = MemoryPolicy(_config()).permits_write(
            "ehr", _candidate(agent_id="intake")
        )

        assert decision.allowed is False


class TestPhiScreen:
    def test_patient_shaped_text_is_refused_by_default(self):
        candidate = _candidate(
            steps=(
                ProcedureStep(0, "Read patient_id from the chart", tool="fhir__x"),
                ProcedureStep(1, "Read address", tool="fhir__y"),
            )
        )

        decision = MemoryPolicy(_config()).permits_write("ehr", candidate)

        assert decision.allowed is False
        assert "patient data" in decision.reason

    def test_it_can_be_enabled_explicitly(self):
        candidate = _candidate(
            name="patient_id-workflow",
            steps=(
                ProcedureStep(0, "Read patient_id", tool="fhir__x"),
                ProcedureStep(1, "Read address", tool="fhir__y"),
            ),
        )

        decision = MemoryPolicy(_config(persist_phi=True)).permits_write(
            "ehr", candidate
        )

        assert decision.allowed is True

    def test_no_values_are_ever_stored_so_there_is_nothing_to_leak(self):
        """The extractor only keeps argument names, so the screen has little to do."""
        extractor = ProcedureExtractor()
        candidate = extractor.extract(
            [_Action("a", keys=("mrn",)), _Action("b", keys=("phone",))],
            agent_id="ehr",
            task_type="allergy-lookup",
        )

        assert candidate is not None
        assert "mrn" in candidate.steps[0].notes
        # …and policy still refuses it:
        assert MemoryPolicy(_config()).permits_write("ehr", candidate).allowed is False


class TestReadEligibility:
    @staticmethod
    def _procedure(**overrides) -> Procedure:
        values = {
            "procedure_id": "p-1",
            "name": "allergy-lookup-workflow",
            "agent_id": "ehr",
            "task_type": "allergy-lookup",
            "status": ProcedureStatus.APPROVED,
            "steps": (
                ProcedureStep(0, "Retrieve the record", tool="fhir__get_patient"),
                ProcedureStep(1, "Summarise it", tool="fhir__list_contacts"),
            ),
        }
        values.update(overrides)
        return Procedure(**values)

    def test_an_approved_clean_procedure_may_be_injected(self):
        assert MemoryPolicy(_config()).permits_read("ehr", self._procedure()) is True

    def test_a_draft_is_never_injected(self):
        assert (
            MemoryPolicy(_config()).permits_read(
                "ehr", self._procedure(status=ProcedureStatus.DRAFT)
            )
            is False
        )

    def test_another_agents_procedure_is_never_injected(self):
        assert (
            MemoryPolicy(_config()).permits_read("ehr", self._procedure(agent_id="intake"))
            is False
        )

    def test_a_phi_flagged_procedure_needs_the_explicit_opt_in(self):
        procedure = self._procedure(name="patient_id-workflow")

        assert MemoryPolicy(_config()).permits_read("ehr", procedure) is False
        assert (
            MemoryPolicy(_config(persist_phi=True)).permits_read("ehr", procedure) is True
        )

    def test_describe_exposes_no_content(self):
        summary = MemoryPolicy(_config()).describe("ehr")

        assert summary["agent_enabled"] is True
        assert "steps" not in summary


class TestExtractor:
    def test_a_clean_two_tool_run_is_accepted(self):
        candidate = ProcedureExtractor().extract(
            [_Action("fhir__a"), _Action("fhir__b")],
            agent_id="ehr",
            task_type="allergy-lookup",
        )

        assert candidate is not None
        assert len(candidate.steps) == 2
        assert candidate.name == "allergy-lookup-workflow"

    def test_a_run_with_a_failure_is_rejected(self):
        candidate = ProcedureExtractor().extract(
            [_Action("fhir__a"), _Action("fhir__b", success=False)],
            agent_id="ehr",
            task_type="allergy-lookup",
        )

        assert candidate is None

    def test_a_single_call_is_not_a_sequence(self):
        candidate = ProcedureExtractor().extract(
            [_Action("fhir__a")], agent_id="ehr", task_type="allergy-lookup"
        )

        assert candidate is None

    def test_a_repeated_single_tool_is_not_a_workflow(self):
        candidate = ProcedureExtractor().extract(
            [_Action("fhir__a"), _Action("fhir__a")],
            agent_id="ehr",
            task_type="allergy-lookup",
        )

        assert candidate is None

    def test_an_empty_run_yields_nothing(self):
        assert (
            ProcedureExtractor().extract([], agent_id="ehr", task_type="x") is None
        )

    def test_foreign_objects_are_ignored(self):
        assert (
            ProcedureExtractor().extract(
                ["not an action", None], agent_id="ehr", task_type="x"
            )
            is None
        )

    def test_notes_record_argument_names_and_duration_only(self):
        candidate = ProcedureExtractor().extract(
            [_Action("fhir__a", keys=("patient_id",), duration=42.0), _Action("fhir__b")],
            agent_id="ehr",
            task_type="allergy-lookup",
        )

        note = candidate.steps[0].notes

        assert "patient_id" in note, "the name is kept"
        assert "42ms" in note
        assert "12345" not in note, "no values exist to leak"

    def test_a_user_scoped_candidate_keeps_its_owner(self):
        candidate = ProcedureExtractor().extract(
            [_Action("a"), _Action("b")],
            agent_id="ehr",
            task_type="x",
            user_id="alice",
        )

        assert candidate.user_id == "alice"

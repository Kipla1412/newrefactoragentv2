"""What the agent did, in words.

A score of 0.83 answers "how good?" but not "what happened?". These tests cover the
action records that carry the second half, and their rendering in a report.
"""

from __future__ import annotations

from types import SimpleNamespace

from evaluation.core.actions import (
    ActionRecord,
    ActionRecorder,
    describe_actions,
)
from evaluation.core.models import EvaluationContext, EvaluationMode, EvaluationResult
from evaluation.reporting.models import CaseResult


class _Result:
    """Stand-in for a tool result object."""

    def __init__(self, success: bool = True, error: str | None = None) -> None:
        self.success = success
        self.error = error


def _recorder_with(*results: _Result, tool: str = "fhir__get_patient_core_by_id"):
    recorder = ActionRecorder()
    for result in results:
        started = recorder.start(tool, {"patient_id": "12345"})
        recorder.finish(started, tool, {"patient_id": "12345"}, result)
    return recorder


class TestActionRecord:
    def test_a_successful_action_reads_as_ok(self):
        record = ActionRecord(
            tool="fhir__list_patient_telecom", success=True, duration_ms=42.0
        )

        assert record.outcome == "ok"
        assert record.describe() == "fhir__list_patient_telecom (ok, 42ms)"

    def test_a_failed_action_reads_as_failed_with_its_error(self):
        record = ActionRecord(
            tool="fhir__get_patient_by_id",
            success=False,
            duration_ms=10.0,
            error="401 Unauthorized",
        )

        assert record.outcome == "failed"
        assert "401 Unauthorized" in record.describe()

    def test_to_dict_is_content_safe(self):
        record = ActionRecord(
            tool="t",
            success=True,
            duration_ms=5.0,
            argument_keys=("patient_id",),
        )

        payload = record.to_dict()

        assert payload["argument_keys"] == ["patient_id"]
        assert "12345" not in str(payload), "argument values must never be stored"

    def test_empty_duration_is_not_rendered(self):
        record = ActionRecord(tool="t", success=True, duration_ms=0.0)

        assert record.describe() == "t (ok)"


class TestActionRecorder:
    def test_it_records_in_order(self):
        recorder = ActionRecorder()
        for name in ("first", "second"):
            started = recorder.start(name, {})
            recorder.finish(started, name, {}, _Result())

        assert [record.tool for record in recorder.records] == ["first", "second"]
        assert len(recorder) == 2

    def test_it_times_each_call(self):
        recorder = _recorder_with(_Result())

        assert recorder.records[0].duration_ms >= 0

    def test_it_keeps_argument_names_not_values(self):
        recorder = _recorder_with(_Result())

        assert recorder.records[0].argument_keys == ("patient_id",)
        assert "12345" not in str(recorder.as_dicts())

    def test_a_failure_records_its_error(self):
        recorder = _recorder_with(_Result(success=False, error="401"))

        assert recorder.records[0].success is False
        assert recorder.records[0].error == "401"

    def test_tools_are_distinct_and_in_first_use_order(self):
        recorder = ActionRecorder()
        for name in ("a", "b", "a"):
            started = recorder.start(name, {})
            recorder.finish(started, name, {}, _Result())

        assert recorder.tools == ("a", "b")

    def test_summary_lists_every_action(self):
        recorder = ActionRecorder()
        started = recorder.start("a", {})
        recorder.finish(started, "a", {}, _Result())
        started = recorder.start("b", {})
        recorder.finish(started, "b", {}, _Result(success=False, error="boom"))

        summary = recorder.summary()

        assert "a (ok" in summary
        assert "b (failed" in summary
        assert "boom" in summary

    def test_summary_of_nothing_says_so(self):
        assert ActionRecorder().summary() == "no tool calls"


class TestDescribeActions:
    def test_it_renders_mappings(self):
        text = describe_actions(
            [{"tool": "a", "success": True, "duration_ms": 12.0}]
        )

        assert text == "a (ok, 12ms)"

    def test_it_tolerates_unknown_shapes(self):
        assert describe_actions([None, {"tool": "x"}]) == "x (unknown)"

    def test_empty_input(self):
        assert describe_actions(()) == "no tool calls"
        assert describe_actions(None) == "no tool calls"


class TestContextNarrative:
    def test_actions_come_from_metadata(self):
        context = EvaluationContext(
            agent_name="ehr",
            metadata={"actions": ({"tool": "a", "success": True},)},
            mode=EvaluationMode.REALTIME,
        )

        assert len(context.actions) == 1
        assert context.describe_actions() == "a (ok)"

    def test_no_actions_says_so(self):
        context = EvaluationContext(agent_name="ehr")

        assert context.describe_actions() == "no tool calls"

    def test_malformed_entries_are_ignored(self):
        context = EvaluationContext(
            agent_name="ehr", metadata={"actions": ("not a mapping",)}
        )

        assert context.actions == ()


class TestReportNarrative:
    @staticmethod
    def _case(**overrides) -> CaseResult:
        values = {
            "case_id": "EHR_001",
            "scenario": "Allergy lookup",
            "answer": "Penicillin.",
            "greeting": None,
            "ok": True,
            "error": None,
            "history_turns": 0,
            "duration_ms": 120.0,
            "checks": (),
            "skipped_checks": (),
            "checks_passed": 0,
            "checks_total": 0,
            "check_score": 1.0,
            "actions": (
                {"tool": "fhir__get_patient_core_by_id", "success": True,
                 "duration_ms": 42.0},
            ),
        }
        values.update(overrides)
        return CaseResult(**values)

    def test_the_narrative_names_the_actions(self):
        case = self._case()

        assert case.action_summary == "fhir__get_patient_core_by_id (ok, 42ms)"
        assert "actions :" in case.narrative

    def test_it_includes_judge_reasoning(self):
        case = self._case(
            llm_scores={"task_completion": 1.0},
            llm_reasons={"task_completion": "retrieved the allergy"},
        )

        narrative = case.narrative

        assert "1.00 task_completion: retrieved the allergy" in narrative

    def test_it_includes_failed_checks(self):
        case = self._case(
            checks=(
                {"name": "no_advice", "passed": False, "detail": "says 'you have'"},
            ),
        )

        assert "FAIL no_advice: says 'you have'" in case.narrative

    def test_it_includes_skipped_metrics(self):
        case = self._case(skipped_checks=("tool_correctness: requires expected_tool_calls",))

        assert "tool_correctness: requires expected_tool_calls" in case.narrative

    def test_actions_are_in_the_dict(self):
        payload = self._case().to_dict()

        assert payload["actions"][0]["tool"] == "fhir__get_patient_core_by_id"
        assert payload["action_summary"]


class TestCaseResultFromEvaluation:
    def test_actions_flow_from_the_context_into_the_report(self):
        context = EvaluationContext(
            agent_name="ehr",
            output="A reply.",
            execution_id="e-1",
            metadata={
                "actions": (
                    {"tool": "a", "success": True, "duration_ms": 5.0},
                )
            },
            mode=EvaluationMode.OFFLINE,
        )
        evaluation = EvaluationResult(context=context, metrics=())

        case = CaseResult.from_evaluation(
            "EHR_001", "scenario", context, evaluation
        )

        assert case.action_summary == "a (ok, 5ms)"

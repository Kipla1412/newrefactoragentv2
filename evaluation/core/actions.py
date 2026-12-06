"""The record of what an agent actually did during one execution.

Evaluation produces a number ("plan_quality: 0.83"), which does not tell a reader
what the agent *did* or why it scored that way. This module supplies the narrative
half: one value object per tool call, plus the summary that turns them into a
sentence.

Design notes:

- **One responsibility per class.** :class:`ActionRecord` describes a *finished*
  action and knows nothing about timing or agents. :class:`ActionRecorder` is the
  collaborator that times a call and produces records. Adding a new detail means
  extending the record, not editing the agent loop.
- **Content stays out.** Tool arguments can carry patient identifiers, so a record
  keeps the argument *names* and never their values. The same policy as
  :mod:`utils.mlflow_spans`.
- **No framework dependencies.** This module imports nothing from the agent,
  evaluation or MLflow layers, so all three can use it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

#: Longest error string kept on a record; an exception can be arbitrarily long.
MAX_ERROR_CHARS = 200

#: How a single action is described, in one word.
OUTCOME_OK = "ok"
OUTCOME_FAILED = "failed"
OUTCOME_UNKNOWN = "unknown"


@dataclass(frozen=True)
class ActionRecord:
    """One tool call that has finished.

    Attributes:
        tool: The tool's name.
        success: Whether the call reported success.
        duration_ms: Wall-clock duration.
        argument_keys: Names of the arguments supplied — never their values.
        error: Short error text when the call failed.
    """

    tool: str
    success: bool
    duration_ms: float
    argument_keys: tuple[str, ...] = ()
    error: str | None = None

    @property
    def outcome(self) -> str:
        """``ok`` or ``failed``."""
        return OUTCOME_OK if self.success else OUTCOME_FAILED

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view, omitting empty fields."""
        record: dict[str, Any] = {
            "tool": self.tool,
            "success": self.success,
            "duration_ms": round(self.duration_ms, 1),
        }
        if self.argument_keys:
            record["argument_keys"] = list(self.argument_keys)
        if self.error:
            record["error"] = self.error
        return record

    def describe(self) -> str:
        """One clause of a sentence: ``"tool (ok, 42ms)"``."""
        text = f"{self.tool} ({self.outcome}"
        if self.duration_ms:
            text += f", {self.duration_ms:.0f}ms"
        text += ")"
        if self.error:
            text += f": {self.error}"
        return text


@dataclass
class ActionRecorder:
    """Collects the actions of one execution, timing each tool call.

    Used as::

        recorder = ActionRecorder()
        tracker = recorder.start("fhir__get_patient_core_by_id", {"id": "123"})
        ... call the tool ...
        recorder.finish(tracker, result)

        recorder.records   # tuple[ActionRecord, ...]
        recorder.summary() # "fhir__get_patient_core_by_id (ok, 42ms)"
    """

    records: list[ActionRecord] = field(default_factory=list)

    def start(self, tool: str, arguments: Mapping[str, Any] | None) -> float:
        """Begin timing one call.

        Args:
            tool: The tool's name.
            arguments: The arguments it was given; only their names are kept.

        Returns:
            A start timestamp, to pass to :meth:`finish`.
        """
        return time.perf_counter()

    def finish(
        self,
        started: float,
        tool: str,
        arguments: Mapping[str, Any] | None,
        result: Any,
    ) -> ActionRecord:
        """Record a finished call and return it.

        Args:
            started: Value returned by :meth:`start`.
            tool: The tool's name.
            arguments: The arguments it was given.
            result: The tool's result object (``success``, ``error``).

        Returns:
            The record that was appended.
        """
        error = None if getattr(result, "success", False) else getattr(result, "error", None)

        record = ActionRecord(
            tool=tool,
            success=bool(getattr(result, "success", False)),
            duration_ms=(time.perf_counter() - started) * 1000,
            argument_keys=tuple(sorted((arguments or {}).keys())),
            error=str(error)[:MAX_ERROR_CHARS] if error else None,
        )
        self.records.append(record)
        return record

    @property
    def tools(self) -> tuple[str, ...]:
        """Distinct tool names used, in first-use order."""
        seen: list[str] = []
        for record in self.records:
            if record.tool not in seen:
                seen.append(record.tool)
        return tuple(seen)

    def as_dicts(self) -> tuple[dict[str, Any], ...]:
        """The records as JSON-serializable mappings, for a context's metadata."""
        return tuple(record.to_dict() for record in self.records)

    def summary(self) -> str:
        """A one-line narrative of the execution, or ``"no tool calls"``."""
        if not self.records:
            return "no tool calls"
        return "; ".join(record.describe() for record in self.records)

    def __len__(self) -> int:
        return len(self.records)


def describe_actions(actions: Any) -> str:
    """Summarise raw action mappings, tolerating anything.

    Accepts what :meth:`ActionRecorder.as_dicts` produces, which is what travels
    through :attr:`~evaluation.core.models.EvaluationContext.metadata`. Tolerant by
    design: this renders a report, and a malformed entry must not break one.

    Args:
        actions: Mappings, or anything else (which yields "no tool calls").

    Returns:
        A one-line summary.
    """
    if not actions:
        return "no tool calls"

    parts: list[str] = []
    for action in actions:
        if not isinstance(action, Mapping):
            continue

        name = action.get("tool") or "unknown tool"
        if action.get("success") is True:
            outcome = OUTCOME_OK
        elif action.get("success") is False:
            outcome = OUTCOME_FAILED
        else:
            outcome = OUTCOME_UNKNOWN

        piece = f"{name} ({outcome}"
        duration = action.get("duration_ms")
        if isinstance(duration, (int, float)) and duration:
            piece += f", {duration:.0f}ms"
        piece += ")"
        if action.get("error"):
            piece += f": {action['error']}"
        parts.append(piece)

    return "; ".join(parts) if parts else "no tool calls"

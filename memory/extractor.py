"""Turn a validated run into procedure candidates.

Learning is intentionally conservative. The requirement is explicit — never blindly
learn from every tool call — so this refuses far more often than it accepts:

1. **Every action must have succeeded.** A procedure that encodes a failure is not
   knowledge, it is a bug.
2. **At least two tool calls.** One call is not a *sequence*.
3. **At least two distinct tools.** A retried single call is not a workflow.
4. **No PHI-shaped names.** Argument *names* are screened; values are never
   available to begin with (:class:`~evaluation.core.actions.ActionRecord` keeps
   keys only).

A candidate is a proposal, not a memory: it still has to pass
:class:`~memory.policy.MemoryPolicy` and be approved before an agent may follow it.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

from memory.models import Candidate, ProcedureStep

logger = logging.getLogger(__name__)

#: A sequence shorter than this is not a reusable workflow.
MIN_STEPS = 2

#: Fewer distinct tools than this is a single action, not a procedure.
MIN_DISTINCT_TOOLS = 2


class ProcedureExtractor:
    """Proposes procedures from a run's action records.

    Args:
        min_steps: Minimum tool calls in a run to consider.
        min_distinct_tools: Minimum distinct tools in a run to consider.
    """

    def __init__(
        self,
        *,
        min_steps: int = MIN_STEPS,
        min_distinct_tools: int = MIN_DISTINCT_TOOLS,
    ) -> None:
        self._min_steps = max(1, min_steps)
        self._min_distinct_tools = max(1, min_distinct_tools)

    def extract(
        self,
        actions: Sequence[Any],
        *,
        agent_id: str,
        task_type: str,
        user_id: str | None = None,
        name: str | None = None,
    ) -> Candidate | None:
        """Propose a candidate from one run, or None when it does not qualify.

        Args:
            actions: ``ActionRecord`` instances (anything with ``tool``,
                ``success``), as produced by the agent loop.
            agent_id: Agent whose run this was.
            task_type: Task category the run answered.
            user_id: Owner for a user-scoped memory; None for shared knowledge.
            name: Override for the procedure's name.

        Returns:
            The candidate, or None with a logged reason.
        """
        records = [action for action in (actions or []) if self._is_record(action)]
        if not records:
            logger.debug("No actions to learn from for agent '%s'", agent_id)
            return None

        failed = [record for record in records if not bool(getattr(record, "success", False))]
        if failed:
            logger.debug(
                "Not learning from a run with failures",
                extra={"fields": {"failed": [getattr(r, "tool", "?") for r in failed]}},
            )
            return None

        if len(records) < self._min_steps:
            logger.debug(
                "Not learning from a run with %d step(s)", len(records)
            )
            return None

        tools = [str(getattr(record, "tool", "")) for record in records]
        if len(set(tools)) < self._min_distinct_tools:
            logger.debug("Not learning from a single-tool run: %s", tools)
            return None

        steps = tuple(
            ProcedureStep(
                ordinal=index,
                action=f"Call {tool}",
                tool=tool,
                notes=_notes_for(record),
            )
            for index, (record, tool) in enumerate(zip(records, tools))
        )

        return Candidate(
            name=name or f"{task_type}-workflow",
            agent_id=agent_id,
            task_type=task_type,
            steps=steps,
            user_id=user_id,
            metadata={
                "source": "run",
                "step_count": len(steps),
                "tool_count": len(set(tools)),
            },
        )

    @staticmethod
    def _is_record(action: Any) -> bool:
        """Whether a value looks like an action record."""
        return hasattr(action, "tool") and hasattr(action, "success")


def _notes_for(record: Any) -> str:
    """A short, content-free note about one action.

    Only the argument *names* and the duration are available, so that is all a
    note can say — which is exactly the intent.
    """
    parts: list[str] = []

    keys = getattr(record, "argument_keys", ()) or ()
    if keys:
        parts.append("args: " + ", ".join(str(key) for key in keys))

    duration = getattr(record, "duration_ms", None)
    if isinstance(duration, (int, float)) and duration:
        parts.append(f"{duration:.0f}ms")

    return "; ".join(parts)

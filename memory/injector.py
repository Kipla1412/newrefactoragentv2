"""Render retrieved procedures as a context section.

Kept separate from both the manager and the ContextManager so that *what a
procedure looks like to a model* is one decision in one place — the same reason
skills have their own section header rather than being pasted ad hoc.

The rendered block goes into the **system message**, beside the active skill, so a
procedure never becomes an extra conversation turn and never duplicates history.
"""

from __future__ import annotations

import logging
from typing import Sequence

from memory.models import Procedure

logger = logging.getLogger(__name__)

#: Header of the injected section. Matches the style of "# Active Skill".
SECTION_HEADER = "## Known procedures"

#: How much of a procedure to render. A prompt section that grows without bound
#: is worse than no section at all.
MAX_PROCEDURES = 3
MAX_STEPS_PER_PROCEDURE = 8


class MemoryInjector:
    """Turns procedures into a system-prompt section.

    Args:
        max_procedures: How many procedures to render.
        max_steps_per_procedure: Longest step list to render per procedure.
        header: Override for the section header.
    """

    def __init__(
        self,
        *,
        max_procedures: int = MAX_PROCEDURES,
        max_steps_per_procedure: int = MAX_STEPS_PER_PROCEDURE,
        header: str = SECTION_HEADER,
    ) -> None:
        self._max_procedures = max(1, max_procedures)
        self._max_steps = max(1, max_steps_per_procedure)
        self._header = header

    def render(self, procedures: Sequence[Procedure]) -> str | None:
        """Render procedures as a prompt section.

        Args:
            procedures: Already filtered by policy and ordered by relevance.

        Returns:
            The section text, or None when there is nothing worth injecting.
        """
        usable = [
            procedure
            for procedure in (procedures or [])
            if procedure.is_injectable and procedure.steps
        ][: self._max_procedures]

        if not usable:
            return None

        lines: list[str] = [
            self._header,
            "",
            "The following procedures have been validated for this task. Follow "
            "them when they fit; they are guidance, not a script.",
        ]

        for procedure in usable:
            lines.append("")
            lines.append(f"### {procedure.name} (task: {procedure.task_type})")
            for step in procedure.steps[: self._max_steps]:
                lines.append(f"- {step.describe()}")
            if len(procedure.steps) > self._max_steps:
                lines.append(
                    f"- … {len(procedure.steps) - self._max_steps} further step(s)"
                )

        logger.debug(
            "Rendered procedures into context",
            extra={"fields": {"procedures": len(usable)}},
        )
        return "\n".join(lines)

"""Eligibility, privacy and retention for procedural memory.

This is the only place that decides whether a memory may be written or read. It is
deliberately separate from storage: the repository knows *how* to persist a
procedure, this knows *whether it may exist at all*.

For a healthcare framework the defaults are closed:

- memory is off unless an agent's configuration enables it;
- anything that looks like patient data is refused unless an operator explicitly
  sets ``persist_phi``;
- an agent can opt out of learning entirely, so a PHI-heavy agent (intake, voice)
  never accumulates procedures even if the layer is enabled.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping

from memory.models import Candidate, Decision, Procedure

logger = logging.getLogger(__name__)

#: Substrings that mark a value as patient data. Matched case-insensitively
#: against step text and argument *names*, never against stored values (there are
#: none). Deliberately broad: a false refusal is harmless, a false accept is not.
PHI_MARKERS: tuple[str, ...] = (
    "patient_id",
    "patientid",
    "patient_name",
    "mrn",
    "medical_record",
    "dob",
    "date_of_birth",
    "birthdate",
    "ssn",
    "social_security",
    "phone",
    "telecom",
    "address",
    "email",
    "nhs",
    "health_card",
    "insurance",
    "diagnosis",
    "medication",
)


def _agent_section(config: Any, agent_id: str) -> Any | None:
    """Return ``memory.agents.<agent_id>`` from a configuration object."""
    memory = getattr(getattr(config, "knowledge", None), "memory", None)
    if memory is None:
        memory = getattr(config, "memory", None)
    if memory is None:
        return None

    agents = getattr(memory, "agents", None) or {}
    return agents.get(agent_id)


class MemoryPolicy:
    """Decides whether memory is permitted for an agent and a payload.

    Args:
        config: Runtime configuration (``memory.*``), or a stand-in exposing the
            same attributes. Duck-typed on purpose so tests need no full Config.
        phi_markers: Override for the deny-list; defaults to :data:`PHI_MARKERS`.
    """

    def __init__(
        self, config: Any, *, phi_markers: Iterable[str] | None = None
    ) -> None:
        self._config = config
        self._phi_markers = tuple(
            marker.lower() for marker in (phi_markers or PHI_MARKERS)
        )

    # Configuration

    @property
    def _memory(self) -> Any | None:
        memory = getattr(getattr(self._config, "knowledge", None), "memory", None)
        return memory if memory is not None else getattr(self._config, "memory", None)

    @property
    def enabled(self) -> bool:
        """Whether the memory layer is on at all."""
        return bool(getattr(self._memory, "enabled", False))

    @property
    def persist_phi(self) -> bool:
        """Whether an operator has explicitly allowed patient data to be stored."""
        return bool(getattr(self._memory, "persist_phi", False))

    def agent_enabled(self, agent_id: str) -> bool:
        """Whether memory is enabled for this agent specifically."""
        if not self.enabled:
            return False
        section = _agent_section(self._config, agent_id)
        return bool(getattr(section, "enabled", False))

    def learns_from_runs(self, agent_id: str) -> bool:
        """Whether this agent may propose procedures from a validated run."""
        if not self.agent_enabled(agent_id):
            return False
        section = _agent_section(self._config, agent_id)
        return bool(getattr(section, "learn_from_runs", False))

    def requires_approval(self, agent_id: str) -> bool:
        """Whether a new procedure needs a human before it is injectable."""
        section = _agent_section(self._config, agent_id)
        return bool(getattr(section, "require_approval", True))

    def task_types(self, agent_id: str) -> tuple[str, ...]:
        """Task categories configured for this agent."""
        section = _agent_section(self._config, agent_id)
        return tuple(getattr(section, "task_types", ()) or ())

    def retention_days(self) -> int:
        """How long a procedure stays readable."""
        return int(getattr(self._memory, "retention_days", 365) or 365)

    def max_procedures(self) -> int:
        """Cap on stored procedures per agent."""
        return int(getattr(self._memory, "max_procedures_per_agent", 200) or 200)

    # Decisions

    def permits_write(self, agent_id: str, candidate: Candidate) -> Decision:
        """Whether a candidate may be stored.

        Order matters: the cheapest and most decisive checks come first, and the
        refusal always names its reason.
        """
        if not self.enabled:
            return Decision(False, "memory is disabled")
        if not self.agent_enabled(agent_id):
            return Decision(False, f"memory is not enabled for agent '{agent_id}'")
        if not self.learns_from_runs(agent_id):
            return Decision(
                False, f"agent '{agent_id}' does not learn from runs"
            )
        if candidate.agent_id != agent_id:
            return Decision(
                False,
                f"candidate belongs to '{candidate.agent_id}', not '{agent_id}'",
            )
        if not candidate.steps:
            return Decision(False, "a procedure needs at least one step")
        if self.contains_phi(candidate) and not self.persist_phi:
            return Decision(
                False,
                "candidate looks like patient data; set memory.persist_phi to "
                "allow it",
            )
        return Decision(True, "eligible")

    def permits_read(self, agent_id: str, procedure: Procedure) -> bool:
        """Whether a stored procedure may be injected into an agent's context."""
        if not self.enabled or not self.agent_enabled(agent_id):
            return False
        if procedure.agent_id != agent_id:
            return False
        if not procedure.is_injectable:
            return False
        return not (self.contains_phi(procedure) and not self.persist_phi)

    def contains_phi(self, payload: Candidate | Procedure) -> bool:
        """Whether a procedure's text or argument names look like patient data.

        Only *names* and prose are inspected: no values are stored anywhere, so
        there is nothing else to check.
        """
        haystack = " ".join(
            [
                payload.name,
                payload.task_type,
                *(step.action for step in payload.steps),
                *(step.tool or "" for step in payload.steps),
                *(step.notes for step in payload.steps),
                *(
                    name
                    for step in payload.steps
                    for name in (step.notes.split() if step.notes else ())
                ),
                *(
                    str(key)
                    for key in (dict(payload.metadata).keys() if payload.metadata else ())
                ),
            ]
        ).lower()

        return any(marker in haystack for marker in self._phi_markers)

    def describe(self, agent_id: str) -> Mapping[str, Any]:
        """A summary for operators and logs (no content)."""
        return {
            "enabled": self.enabled,
            "agent_enabled": self.agent_enabled(agent_id),
            "learns_from_runs": self.learns_from_runs(agent_id),
            "require_approval": self.requires_approval(agent_id),
            "task_types": self.task_types(agent_id),
            "persist_phi": self.persist_phi,
            "retention_days": self.retention_days(),
            "max_procedures": self.max_procedures(),
        }

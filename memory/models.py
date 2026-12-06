"""Domain models for procedural memory.

A **procedure** is reusable operational knowledge: a workflow, a task strategy, or
a validated tool-calling sequence that an agent can follow again. It is structured
data, deliberately — not free text with an embedding attached. That is what makes
exact lookup, versioning and an approval lifecycle possible without a vector
store.

Two scopes exist, and the distinction is load-bearing for privacy:

- ``user_id is None`` — **shared agent knowledge**. A procedure that belongs to
  the agent itself ("here is how an allergy lookup is done").
- ``user_id`` set — **that user's** knowledge. Never visible to another user.

The repository enforces the boundary in SQL; these models only describe it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping


class ProcedureStatus(str, Enum):
    """Lifecycle position of a procedure.

    Only :attr:`APPROVED` is ever injected into an agent's context. A procedure
    starts as :attr:`DRAFT` so that learning from a run cannot silently change
    agent behaviour until a human approves it.
    """

    DRAFT = "draft"
    APPROVED = "approved"
    RETIRED = "retired"


class MemoryScope(str, Enum):
    """Who a memory belongs to."""

    #: Shared knowledge for one agent; visible to every user of that agent.
    AGENT = "agent"
    #: Belongs to one user; never visible to another.
    USER = "user"


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ProcedureStep:
    """One step of a procedure.

    Attributes:
        ordinal: Position in the sequence, from 0.
        action: What to do, in imperative prose.
        tool: Tool this step calls, when the step is a tool call.
        notes: Optional operational detail.
    """

    ordinal: int
    action: str
    tool: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view."""
        payload: dict[str, Any] = {"ordinal": self.ordinal, "action": self.action}
        if self.tool:
            payload["tool"] = self.tool
        if self.notes:
            payload["notes"] = self.notes
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProcedureStep":
        """Rebuild a step from :meth:`to_dict` output."""
        return cls(
            ordinal=int(payload.get("ordinal", 0)),
            action=str(payload.get("action", "")),
            tool=payload.get("tool") or None,
            notes=str(payload.get("notes", "")),
        )

    def describe(self) -> str:
        """One line, for a prompt section."""
        if self.tool:
            return f"{self.ordinal + 1}. {self.action} (tool: {self.tool})"
        return f"{self.ordinal + 1}. {self.action}"


@dataclass(frozen=True)
class Procedure:
    """A reusable workflow an agent can follow.

    Attributes:
        procedure_id: Stable identifier.
        name: Short name, unique within ``(agent_id, version)``.
        agent_id: Agent this belongs to, e.g. ``"ehr"``.
        user_id: Owner, or None for shared agent knowledge.
        task_type: Category used for lookup, e.g. ``"allergy-lookup"``.
        version: Monotonic per name; an update appends, never overwrites.
        status: Lifecycle position; only ``APPROVED`` is injectable.
        steps: The ordered steps.
        created_at: When this version was written.
        updated_at: When this version last changed.
        approved_by: Who approved it, when approved.
        metadata: Non-content extras (source run id, confidence, ...).
    """

    procedure_id: str
    name: str
    agent_id: str
    task_type: str
    version: int = 1
    status: ProcedureStatus = ProcedureStatus.DRAFT
    steps: tuple[ProcedureStep, ...] = ()
    user_id: str | None = None
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    approved_by: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def scope(self) -> MemoryScope:
        """Whether this is shared agent knowledge or one user's."""
        return MemoryScope.AGENT if self.user_id is None else MemoryScope.USER

    @property
    def is_injectable(self) -> bool:
        """Only approved procedures may reach an agent's context."""
        return self.status == ProcedureStatus.APPROVED

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view."""
        return {
            "procedure_id": self.procedure_id,
            "name": self.name,
            "agent_id": self.agent_id,
            "task_type": self.task_type,
            "version": self.version,
            "status": self.status.value,
            "steps": [step.to_dict() for step in self.steps],
            "user_id": self.user_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "approved_by": self.approved_by,
            "metadata": dict(self.metadata),
        }

    def with_status(
        self, status: ProcedureStatus, *, approved_by: str | None = None
    ) -> "Procedure":
        """Return a copy in a new status."""
        return replace(
            self,
            status=status,
            approved_by=approved_by or self.approved_by,
            updated_at=utc_now(),
        )

    def with_steps(self, steps: tuple[ProcedureStep, ...]) -> "Procedure":
        """Return a copy with different steps."""
        return replace(self, steps=steps, updated_at=utc_now())

    def describe(self) -> str:
        """A prompt-ready block: the name, task type and numbered steps."""
        lines = [f"### {self.name} (task: {self.task_type})"]
        lines.extend(step.describe() for step in self.steps)
        return "\n".join(lines)


@dataclass(frozen=True)
class ProcedureQuery:
    """A structured lookup. Not a similarity search.

    Attributes:
        agent_id: Required scope — an agent never sees another agent's procedures.
        user_id: Include this user's procedures alongside shared agent knowledge.
        task_type: Restrict to one task category when given.
        statuses: Which lifecycle states to return.
        limit: Maximum results.
    """

    agent_id: str
    user_id: str | None = None
    task_type: str | None = None
    statuses: tuple[ProcedureStatus, ...] = (ProcedureStatus.APPROVED,)
    limit: int = 5

    def __post_init__(self) -> None:
        if not self.agent_id or not self.agent_id.strip():
            raise ValueError("ProcedureQuery requires an agent_id")
        if self.limit < 1:
            raise ValueError("ProcedureQuery limit must be at least 1")


@dataclass(frozen=True)
class Candidate:
    """A procedure proposed by extraction, before policy and approval.

    Kept separate from :class:`Procedure` so that "what a run looked like" is
    never confused with "what an agent is allowed to follow".
    """

    name: str
    agent_id: str
    task_type: str
    steps: tuple[ProcedureStep, ...]
    user_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def scope(self) -> MemoryScope:
        """Whether the candidate would be shared or user-scoped."""
        return MemoryScope.AGENT if self.user_id is None else MemoryScope.USER

    def to_procedure(self, procedure_id: str) -> Procedure:
        """Materialise the candidate as a DRAFT procedure."""
        return Procedure(
            procedure_id=procedure_id,
            name=self.name,
            agent_id=self.agent_id,
            task_type=self.task_type,
            steps=self.steps,
            user_id=self.user_id,
            status=ProcedureStatus.DRAFT,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class Decision:
    """The outcome of a policy check, with the reason.

    A refusal always carries why, so a dropped memory is explainable rather than
    mysterious.
    """

    allowed: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.allowed

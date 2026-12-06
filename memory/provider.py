"""The memory port — what the rest of the framework is allowed to call.

The manager, agents and injector depend on this protocol, never on SQLite. That is
what keeps a semantic backend (Mem0 with an embedder) a drop-in later: it has to
implement these methods, and nothing else changes.

Deliberately synchronous. A procedure lookup is an indexed read on a local
database, so an async signature would add ceremony without concurrency; the
manager wraps calls in ``asyncio.to_thread``/``wait_for`` where it matters.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from memory.models import Procedure, ProcedureQuery


@runtime_checkable
class MemoryProvider(Protocol):
    """Storage and lifecycle for procedures."""

    def add(self, procedure: Procedure) -> str:
        """Store a procedure.

        Returns:
            The stored ``procedure_id``.

        Raises:
            MemoryConflictError: If the same ``(agent_id, name, version)`` exists.
        """
        ...

    def get(self, procedure_id: str) -> Procedure | None:
        """Return one procedure, or None."""
        ...

    def lookup(self, query: ProcedureQuery) -> list[Procedure]:
        """Return procedures matching the query.

        Implementations **must** filter by ``agent_id``, and must return a user's
        procedures only when ``query.user_id`` matches. Isolating users is a
        storage-level guarantee, not a caller convention.
        """
        ...

    def update(self, procedure_id: str, **changes: Any) -> Procedure:
        """Write a new version with the given changes, retiring the old one.

        Returns:
            The new version.

        Raises:
            ProcedureNotFoundError: If the id is unknown.
        """
        ...

    def approve(self, procedure_id: str, approver: str) -> Procedure:
        """Mark a procedure approved, making it injectable."""
        ...

    def delete(self, procedure_id: str) -> bool:
        """Delete one procedure. Returns whether anything was removed."""
        ...

    def delete_scope(self, agent_id: str, user_id: str | None = None) -> int:
        """Delete every procedure in a scope. Returns the count removed."""
        ...

    def names(self) -> list[str]:
        """Every stored procedure name, for an operator listing."""
        ...

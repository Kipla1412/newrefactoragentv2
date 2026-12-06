"""Mem0 adapter — reserved, and deliberately unusable for procedural memory.

This module exists so the intent is explicit and testable rather than buried in a
conversation: Mem0 was evaluated for this requirement and rejected, with evidence.
It implements :class:`~memory.provider.MemoryProvider` so that a *semantic* memory
(a future, separate requirement) can reuse the same seam.

Why procedural memory is not a fit (verified against Mem0's documentation and
issue tracker, not assumed):

1. **Mem0 OSS requires an embedder and a vector store.** Its own prerequisites
   list "a running vector store such as Qdrant or Postgres + pgvector" and "API
   keys for your chosen LLM and embedder providers".
2. **Even `add(..., infer=False)` embeds.** `infer=False` skips fact extraction
   and "stores raw messages", but still performs N embedding calls (mem0 issue
   #7775). There is no write path without an embedder.
3. **Retrieval is similarity, not identity.** `search()` returns a `score`. A
   procedure is fetched by agent + task type + status — exact equality — which a
   vector index answers poorly and an indexed SQL predicate answers exactly.

So selecting ``provider: mem0`` raises, naming the reason. It does not silently
degrade, and it does not quietly pull an embedding provider into a clinical
framework.

To use this module for genuine semantic memory:

- install ``mem0ai`` plus the chosen vector store and embedder
- pass ``allow_external_calls: true`` (it calls out of process)
- implement the four unimplemented methods against ``mem0.Memory``
"""

from __future__ import annotations

import logging
from typing import Any

from memory.errors import MemoryUnavailableError
from memory.models import Procedure, ProcedureQuery

logger = logging.getLogger(__name__)

#: The install line an operator needs before this adapter could run at all.
INSTALL_HINT = "uv pip install mem0ai qdrant-client"

#: Named in the error so the limitation is auditable, not folklore.
LIMITATION = (
    "Mem0 OSS cannot store procedural memory without an embedder and a vector "
    "store: every add() embeds its payload, even with infer=False, and search() "
    "retrieves by similarity rather than by agent and task type. "
    f"Install ({INSTALL_HINT}) and use provider='semantic' only for genuine "
    "semantic memory; for procedures use provider='structured'."
)


class Mem0Adapter:
    """A :class:`~memory.provider.MemoryProvider` that refuses to pretend.

    Args:
        memory: A pre-built ``mem0.Memory`` instance. When None, construction
            still succeeds but :meth:`add` and :meth:`lookup` raise
            :class:`~memory.errors.MemoryUnavailableError`.
    """

    def __init__(self, memory: Any | None = None) -> None:
        self._memory = memory

    @property
    def available(self) -> bool:
        """Whether a Mem0 backend was supplied."""
        return self._memory is not None

    def _require(self) -> Any:
        """Return the backend, or raise with the verified limitation."""
        if self._memory is None:
            raise MemoryUnavailableError(LIMITATION)
        return self._memory

    def add(self, procedure: Procedure) -> str:
        """Unavailable: storing a procedure would embed it."""
        self._require()
        raise MemoryUnavailableError(
            "Mem0 stores unstructured text with an embedding; a procedure is "
            "structured and belongs in provider='structured'."
        )

    def lookup(self, query: ProcedureQuery) -> list[Procedure]:
        """Unavailable: Mem0 retrieves by similarity, not by identity."""
        self._require()
        raise MemoryUnavailableError(
            "Mem0 search() returns nearest neighbours by score; procedures are "
            "fetched by agent + task type + status."
        )

    def get(self, procedure_id: str) -> Procedure | None:
        """Unavailable."""
        self._require()
        raise MemoryUnavailableError(LIMITATION)

    def update(self, procedure_id: str, **changes: Any) -> Procedure:
        """Unavailable: Mem0 has no append-only version lifecycle."""
        self._require()
        raise MemoryUnavailableError(
            "Mem0 has no version history or approval lifecycle; a procedure "
            "update must append a version and retire the previous one."
        )

    def approve(self, procedure_id: str, approver: str) -> Procedure:
        """Unavailable: approval is a procedural-memory concept."""
        self._require()
        raise MemoryUnavailableError(
            "Mem0 has no approval lifecycle, which procedural memory requires "
            "before a learned workflow may reach an agent."
        )

    def delete(self, procedure_id: str) -> bool:
        """Unavailable."""
        self._require()
        raise MemoryUnavailableError(LIMITATION)

    def delete_scope(self, agent_id: str, user_id: str | None = None) -> int:
        """Unavailable."""
        self._require()
        raise MemoryUnavailableError(LIMITATION)

    def names(self) -> list[str]:
        """Return nothing: no procedures are stored here."""
        return []

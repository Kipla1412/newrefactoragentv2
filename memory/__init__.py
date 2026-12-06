"""Procedural memory: reusable workflows, not conversation history.

Layout:

=========================  =====================================================
Module                     Responsibility
=========================  =====================================================
``memory.models``          Procedure, ProcedureStep, ProcedureQuery, Candidate
``memory.provider``        MemoryProvider — the port everything depends on
``memory.repository``      SqliteProcedureRepository — the structured store
``memory.policy``          MemoryPolicy — eligibility, privacy, retention
``memory.extractor``       ProcedureExtractor — validated run -> candidate
``memory.manager``         MemoryManager — async capture, recall, failure isolation
``memory.injector``        MemoryInjector — procedures -> prompt section
``memory.composition``     build/get/attach — the composition root
``memory.adapters``        Mem0Adapter (reserved), ScopedUserMemory
=========================  =====================================================

Semantic backends are deliberately not implemented; see ``docs/memory.md``.
"""

from memory.models import (
    Candidate,
    Decision,
    MemoryScope,
    Procedure,
    ProcedureQuery,
    ProcedureStatus,
    ProcedureStep,
)

__all__ = [
    "Candidate",
    "Decision",
    "MemoryScope",
    "Procedure",
    "ProcedureQuery",
    "ProcedureStatus",
    "ProcedureStep",
]

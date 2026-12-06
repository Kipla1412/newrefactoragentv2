"""Errors raised by the memory layer.

Every one of these is caught at the boundary — ``MemoryManager`` — because memory
is optional infrastructure: a failure must be logged and dropped, never surfaced
to a user or an agent turn.
"""

from __future__ import annotations


class MemoryError_(Exception):
    """Base class for memory-layer errors."""


class MemoryDisabledError(MemoryError_):
    """Memory is not enabled for this agent or this process."""


class MemoryConflictError(MemoryError_):
    """A procedure with the same name and version already exists."""


class ProcedureNotFoundError(MemoryError_):
    """The requested procedure does not exist."""


class MemoryPolicyError(MemoryError_):
    """A write was refused by policy; carries the reason."""


class MemoryUnavailableError(MemoryError_):
    """A backend is configured but cannot be used (missing dependency, etc.)."""

"""Composition root for procedural memory.

The only module that knows every part at once: which provider, which policy, which
collaborators. Everything else depends on abstractions, so a semantic backend is a
new provider here and nothing more.

Also supplies :func:`attach_memory`, called from ``AgentFactory`` beside
``attach_observer`` — the single place agents are constructed, so memory reaches
every entry point without any router knowing about it.
"""

from __future__ import annotations

import logging
from typing import Any

from memory.extractor import ProcedureExtractor
from memory.injector import MemoryInjector
from memory.manager import MemoryManager
from memory.policy import MemoryPolicy
from memory.provider import MemoryProvider
from memory.repository import SqliteProcedureRepository

logger = logging.getLogger(__name__)

#: Provider name -> factory. ``mem0`` is deliberately absent: it cannot serve
#: procedural memory without an embedder and a vector store (see docs/memory.md).
PROVIDERS = ("structured",)

#: The process-wide manager, like ``get_mlflow_tracker``: the SQLite connection
#: and the async task set must not be duplicated per agent.
_manager: MemoryManager | None = None
_manager_built = False


def build_provider(config: Any) -> MemoryProvider:
    """Build the configured provider.

    Args:
        config: Runtime configuration.

    Returns:
        The provider.

    Raises:
        ValueError: If the configured provider name is not implemented, naming the
            reason for the reserved ``mem0`` slot.
    """
    memory = _memory_section(config)
    name = getattr(memory, "provider", "structured")

    if name == "mem0":
        raise ValueError(
            "The 'mem0' provider cannot serve procedural memory: Mem0 OSS requires "
            "an embedder and a vector store for every write, even with "
            "infer=False, and retrieves by similarity rather than by agent and "
            "task type. Use provider='structured'. See docs/memory.md."
        )
    if name not in PROVIDERS:
        raise ValueError(
            f"Unknown memory provider '{name}'. Implemented: {', '.join(PROVIDERS)}"
        )

    return SqliteProcedureRepository(getattr(memory, "path", ":memory:"))


def build_manager(config: Any, *, provider: MemoryProvider | None = None) -> MemoryManager:
    """Build a manager from configuration.

    Args:
        config: Runtime configuration.
        provider: Override for the store (tests inject one).

    Returns:
        The manager. Disabled when ``memory.enabled`` is false.
    """
    memory = _memory_section(config)
    return MemoryManager(
        provider=provider if provider is not None else build_provider(config),
        policy=MemoryPolicy(config),
        extractor=ProcedureExtractor(),
        injector=MemoryInjector(),
        timeout=float(getattr(memory, "timeout", 2.0) or 2.0),
        enabled=bool(getattr(memory, "enabled", False)),
    )


def get_memory_manager(config: Any = None) -> MemoryManager | None:
    """Return the process-wide manager, building it once.

    Returns:
        The manager, or None when memory is disabled (the default).
    """
    global _manager, _manager_built

    memory = _memory_section(config)
    if not getattr(memory, "enabled", False):
        return None

    if not _manager_built:
        _manager_built = True
        try:
            _manager = build_manager(config)
        except Exception as exc:  # noqa: BLE001 - memory is optional
            logger.warning("Procedural memory is unavailable: %s", exc)
            _manager = None

    return _manager


def reset_memory_manager() -> None:
    """Drop the cached manager (tests, and config reload)."""
    global _manager, _manager_built
    if _manager is not None:
        _manager.provider.close() if hasattr(_manager.provider, "close") else None
    _manager = None
    _manager_built = False


def attach_memory(agent: Any, config: Any = None) -> bool:
    """Attach the memory manager to an agent, when it is available.

    Never raises: an agent that cannot use memory must still be usable.

    Args:
        agent: The agent instance.
        config: Runtime configuration.

    Returns:
        True when a manager was attached.
    """
    try:
        manager = get_memory_manager(config)
        if manager is None:
            return False
        agent.memory_manager = manager
        return True
    except Exception as exc:  # noqa: BLE001 - memory is optional
        logger.debug("Procedural memory not attached: %s", exc)
        return False


def _memory_section(config: Any) -> Any | None:
    """Return ``config.knowledge.memory`` (or ``config.memory``) if present."""
    if config is None:
        return None
    memory = getattr(getattr(config, "knowledge", None), "memory", None)
    return memory if memory is not None else getattr(config, "memory", None)

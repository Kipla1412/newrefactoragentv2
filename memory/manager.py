"""Orchestration for procedural memory.

Owns the three things no other component should: the async task lifecycle, the
policy gate, and failure isolation. Everything else here is a collaborator —
provider, policy, extractor, injector — injected so that this class can be tested
without a database and swapped without a rewrite.

The contract mirrors :class:`evaluation.runtime.observer.EvaluationObserver`,
because the same reasoning applies: memory must never block or break an agent
turn.

- :meth:`recall` is synchronous-fast (an indexed SQLite read) and returns text
  ready to inject; every failure degrades to "no memories".
- :meth:`record` schedules a background task and returns immediately.
- :meth:`drain` flushes pending work at shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from memory.extractor import ProcedureExtractor
from memory.injector import MemoryInjector
from memory.models import Candidate, ProcedureQuery, ProcedureStatus
from memory.policy import MemoryPolicy
from memory.provider import MemoryProvider

logger = logging.getLogger(__name__)

#: Executions remembered for de-duplication, like the evaluation observer.
DEFAULT_REMEMBERED = 512


@dataclass(frozen=True)
class Recall:
    """What a recall produced.

    Attributes:
        text: The rendered section, or None when nothing applies.
        procedures: The procedures that were injected.
        reason: Why nothing was injected, when that is the case.
    """

    text: str | None = None
    procedures: tuple[Any, ...] = ()
    reason: str = ""

    @property
    def injected(self) -> bool:
        """Whether anything reached the context."""
        return self.text is not None


@dataclass
class MemoryManager:
    """Coordinates recall and capture.

    Args:
        provider: Storage for procedures.
        policy: Eligibility and privacy decisions.
        extractor: Proposes candidates from validated runs.
        injector: Renders procedures for the prompt.
        timeout: Per-operation budget. Memory is best-effort, so a slow store is
            abandoned rather than allowed to stall a turn.
        max_concurrency: Cap on simultaneous capture tasks.
        enabled: Master switch; when False every method is a no-op.
    """

    provider: MemoryProvider
    policy: MemoryPolicy
    extractor: ProcedureExtractor = field(default_factory=ProcedureExtractor)
    injector: MemoryInjector = field(default_factory=MemoryInjector)
    timeout: float = 2.0
    max_concurrency: int = 2
    enabled: bool = True

    def __post_init__(self) -> None:
        self._tasks: set[asyncio.Task] = set()
        self._semaphore = asyncio.Semaphore(max(1, self.max_concurrency))
        self._seen: dict[str, None] = {}
        self._stats = {"recalled": 0, "captured": 0, "refused": 0, "failed": 0}

    # Introspection

    @property
    def stats(self) -> dict[str, int]:
        """Counters for observability."""
        return {**self._stats, "pending": len(self._tasks)}

    @property
    def pending(self) -> int:
        """Number of captures still running."""
        return len(self._tasks)

    # Recall

    def recall(
        self,
        *,
        agent_id: str,
        user_id: str | None = None,
        task_type: str | None = None,
        limit: int = 3,
    ) -> Recall:
        """Retrieve procedures for injection.

        Never raises: a failure returns an empty :class:`Recall` with a reason, so
        the agent proceeds without memory rather than failing.

        Args:
            agent_id: The agent asking, e.g. ``"ehr"``.
            user_id: The requesting user, so their own procedures are included.
            task_type: Restrict to one category; None returns the agent's recent
                procedures regardless of task.
            limit: Maximum procedures to inject.

        Returns:
            The rendered section and what it contains.
        """
        if not self.enabled:
            return Recall(reason="memory is disabled")
        if not self.policy.agent_enabled(agent_id):
            return Recall(reason=f"memory is not enabled for agent '{agent_id}'")

        query = ProcedureQuery(
            agent_id=agent_id,
            user_id=user_id,
            task_type=task_type,
            statuses=(ProcedureStatus.APPROVED,),
            limit=limit,
        )

        try:
            procedures = self.provider.lookup(query)
        except Exception as exc:  # noqa: BLE001 - memory is best-effort
            self._stats["failed"] += 1
            logger.warning("Memory recall failed for agent '%s': %s", agent_id, exc)
            return Recall(reason="memory lookup failed")

        readable = tuple(
            procedure
            for procedure in procedures
            if self.policy.permits_read(agent_id, procedure)
        )

        if not readable:
            return Recall(reason="no applicable procedures")

        text = self.injector.render(readable)
        if text is None:
            return Recall(reason="no applicable procedures")

        self._stats["recalled"] += 1
        logger.debug(
            "Recalled procedures",
            extra={
                "fields": {
                    "agent": agent_id,
                    "count": len(readable),
                    "task_type": task_type or "",
                }
            },
        )
        return Recall(text=text, procedures=readable)

    # Capture

    def record(
        self,
        *,
        agent_id: str,
        actions: Sequence[Any],
        task_type: str,
        user_id: str | None = None,
        source_id: str | None = None,
    ) -> bool:
        """Propose a procedure from a finished run, in the background.

        Returns immediately. Always False when there is nothing to learn from, so
        the caller can ignore the result entirely.

        Args:
            agent_id: Agent whose run this was.
            actions: The run's action records.
            task_type: Task category the run answered.
            user_id: Owner for user-scoped memory; None for shared knowledge.
            source_id: Execution id, used to avoid learning the same run twice.

        Returns:
            True when a capture task was scheduled.
        """
        if not self.enabled:
            return False
        if not self.policy.learns_from_runs(agent_id):
            return False

        key = source_id or f"{agent_id}:{uuid.uuid4()}"
        if key in self._seen:
            logger.debug("Skipping duplicate memory capture for %s", key)
            return False
        self._seen[key] = None
        while len(self._seen) > DEFAULT_REMEMBERED:
            self._seen.pop(next(iter(self._seen)))

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Called outside a loop (a sync script or a test): memory is
            # best-effort, so drop it rather than block the caller.
            logger.debug("No running event loop; memory capture not scheduled")
            return False

        task = loop.create_task(
            self._capture(
                agent_id=agent_id,
                actions=actions,
                task_type=task_type,
                user_id=user_id,
            ),
            name=f"memory-capture:{agent_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    def record_now(
        self,
        *,
        agent_id: str,
        actions: Sequence[Any],
        task_type: str,
        user_id: str | None = None,
    ) -> Any | None:
        """Propose and store a procedure synchronously.

        The same path as :meth:`record` minus the scheduling, for CLI operators and
        tests that want the stored result.

        Returns:
            The stored procedure, or None when the run does not qualify or policy
            refuses it.
        """
        candidate = self.extractor.extract(
            actions, agent_id=agent_id, task_type=task_type, user_id=user_id
        )
        if candidate is None:
            return None

        decision = self.policy.permits_write(agent_id, candidate)
        if not decision.allowed:
            self._stats["refused"] += 1
            logger.debug(
                "Memory candidate refused: %s",
                decision.reason,
                extra={"fields": {"agent": agent_id, "reason": decision.reason}},
            )
            return None

        status = (
            ProcedureStatus.DRAFT
            if self.policy.requires_approval(agent_id)
            else ProcedureStatus.APPROVED
        )
        stored = self.provider.add_candidate(candidate, status=status)
        self._stats["captured"] += 1
        return stored

    async def drain(self, timeout: float = 5.0) -> None:
        """Wait for in-flight captures so shutdown loses nothing.

        Args:
            timeout: How long to wait before abandoning the remainder.
        """
        if not self._tasks:
            return

        pending = list(self._tasks)
        logger.debug("Draining %d memory capture(s)", len(pending))
        done, still_pending = await asyncio.wait(pending, timeout=timeout)

        if still_pending:
            for task in still_pending:
                task.cancel()
            logger.warning(
                "Abandoned %d memory capture(s) after %.1fs",
                len(still_pending),
                timeout,
            )
            await asyncio.gather(*still_pending, return_exceptions=True)

    # Internals

    async def _capture(
        self,
        *,
        agent_id: str,
        actions: Sequence[Any],
        task_type: str,
        user_id: str | None,
    ) -> None:
        """Run one capture under the concurrency and time budget.

        Swallows everything: a memory failure must never surface.
        """
        try:
            async with self._semaphore:
                await asyncio.wait_for(
                    asyncio.to_thread(
                        self.record_now,
                        agent_id=agent_id,
                        actions=actions,
                        task_type=task_type,
                        user_id=user_id,
                    ),
                    timeout=self.timeout,
                )
        except asyncio.TimeoutError:
            self._stats["failed"] += 1
            logger.warning(
                "Memory capture timed out after %.1fs", self.timeout
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - memory must never break a turn
            self._stats["failed"] += 1
            logger.exception("Memory capture failed for agent '%s'", agent_id)

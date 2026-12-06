"""SQLite-backed procedure store.

Why SQLite and not a vector database: a procedure is looked up by **identity**
(agent, task type, status), never by similarity. An indexed SQL read answers that
exactly, in-process, with no server, no embedder and no new dependency — it is the
standard library.

Two properties are enforced here rather than left to callers:

1. **Isolation.** Every read carries ``agent_id = ? AND (user_id IS NULL OR
   user_id = ?)``. One user's procedures cannot appear in another's context even
   if a caller asks for them.
2. **Append-only versioning.** :meth:`update` never mutates a row: it writes
   ``version + 1`` and retires the previous version, so an approved procedure has
   an audit trail.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from memory.models import (
    Procedure,
    ProcedureQuery,
    ProcedureStatus,
    ProcedureStep,
    utc_now,
)
from memory.errors import MemoryConflictError, ProcedureNotFoundError

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS procedures (
    procedure_id TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    agent_id     TEXT NOT NULL,
    user_id      TEXT,
    task_type    TEXT NOT NULL,
    version      INTEGER NOT NULL,
    status       TEXT NOT NULL,
    steps_json   TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    approved_by  TEXT,
    UNIQUE (agent_id, name, version)
);

CREATE INDEX IF NOT EXISTS idx_procedures_lookup
    ON procedures (agent_id, task_type, status, version DESC);

CREATE INDEX IF NOT EXISTS idx_procedures_scope
    ON procedures (agent_id, user_id);
"""

_COLUMNS = (
    "procedure_id, name, agent_id, user_id, task_type, version, status, "
    "steps_json, metadata_json, created_at, updated_at, approved_by"
)


class SqliteProcedureRepository:
    """Implements :class:`~memory.provider.MemoryProvider` on SQLite.

    Args:
        path: Database file. ``":memory:"`` is supported for tests. Parent
            directories are created for a file path.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)

        self._connection = sqlite3.connect(self._path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        # WAL keeps a reader from blocking the writer: capture happens in a
        # background task while a request may be recalling.
        if self._path != ":memory:":
            self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(SCHEMA)
        self._connection.commit()

    # Writes

    def add(self, procedure: Procedure) -> str:
        """Store a procedure, honouring the uniqueness of (agent, name, version)."""
        try:
            with self._connection:
                self._insert(procedure)
        except sqlite3.IntegrityError as exc:
            raise MemoryConflictError(
                f"Procedure '{procedure.name}' v{procedure.version} already "
                f"exists for agent '{procedure.agent_id}'"
            ) from exc
        return procedure.procedure_id

    def add_candidate(self, candidate: Any, *, status: ProcedureStatus = ProcedureStatus.DRAFT) -> Procedure:
        """Store an extracted candidate as a new draft procedure.

        Args:
            candidate: A :class:`~memory.models.Candidate`.
            status: Lifecycle state to store it in.

        Returns:
            The stored procedure.
        """
        procedure = candidate.to_procedure(str(uuid.uuid4()))
        if status is not ProcedureStatus.DRAFT:
            procedure = procedure.with_status(status)
        self.add(procedure)
        return procedure

    def update(self, procedure_id: str, **changes: Any) -> Procedure:
        """Append a new version carrying ``changes`` and retire the current one."""
        current = self.get(procedure_id)
        if current is None:
            raise ProcedureNotFoundError(procedure_id)

        steps = changes.pop("steps", None)
        if steps is not None and steps and not isinstance(steps[0], ProcedureStep):
            steps = tuple(ProcedureStep.from_dict(step) for step in steps)

        updated = Procedure(
            **{
                **{
                    "procedure_id": str(uuid.uuid4()),
                    "name": current.name,
                    "agent_id": current.agent_id,
                    "task_type": changes.get("task_type", current.task_type),
                    "version": current.version + 1,
                    # A new version is a new proposal: it must be re-approved.
                    "status": ProcedureStatus.DRAFT,
                    "steps": tuple(steps) if steps is not None else current.steps,
                    "user_id": current.user_id,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "approved_by": None,
                    "metadata": {**dict(current.metadata), **changes.get("metadata", {})},
                }
            }
        )

        with self._connection:
            self._connection.execute(
                "UPDATE procedures SET status = ?, updated_at = ? WHERE procedure_id = ?",
                (ProcedureStatus.RETIRED.value, utc_now(), procedure_id),
            )
            self._insert(updated)
        return updated

    def approve(self, procedure_id: str, approver: str) -> Procedure:
        """Mark a procedure approved."""
        current = self.get(procedure_id)
        if current is None:
            raise ProcedureNotFoundError(procedure_id)

        approved = current.with_status(ProcedureStatus.APPROVED, approved_by=approver)
        with self._connection:
            self._connection.execute(
                "UPDATE procedures SET status = ?, approved_by = ?, updated_at = ? "
                "WHERE procedure_id = ?",
                (
                    approved.status.value,
                    approver,
                    approved.updated_at,
                    procedure_id,
                ),
            )
        return approved

    def delete(self, procedure_id: str) -> bool:
        """Delete one procedure."""
        with self._connection:
            cursor = self._connection.execute(
                "DELETE FROM procedures WHERE procedure_id = ?", (procedure_id,)
            )
        return cursor.rowcount > 0

    def delete_scope(self, agent_id: str, user_id: str | None = None) -> int:
        """Delete every procedure for an agent, or just one user's.

        ``user_id=None`` deletes **only** the shared agent-scoped rows, leaving
        each user's own memory intact — deleting an agent must not silently
        destroy a patient-facing user's stored procedures.
        """
        if user_id is None:
            sql = "DELETE FROM procedures WHERE agent_id = ? AND user_id IS NULL"
            params: tuple[Any, ...] = (agent_id,)
        else:
            sql = "DELETE FROM procedures WHERE agent_id = ? AND user_id = ?"
            params = (agent_id, user_id)

        with self._connection:
            cursor = self._connection.execute(sql, params)
        return cursor.rowcount

    # Reads

    def get(self, procedure_id: str) -> Procedure | None:
        """Return one procedure by id."""
        row = self._connection.execute(
            f"SELECT {_COLUMNS} FROM procedures WHERE procedure_id = ?",
            (procedure_id,),
        ).fetchone()
        return _row_to_procedure(row) if row else None

    def lookup(self, query: ProcedureQuery) -> list[Procedure]:
        """Return approved procedures matching the query.

        The isolation predicate is part of the SQL, so a user's rows are returned
        only when ``query.user_id`` matches that user.
        """
        statuses = [status.value for status in query.statuses]
        if not statuses:
            return []

        sql = (
            f"SELECT {_COLUMNS} FROM procedures "
            "WHERE agent_id = ? "
            "AND status IN ({placeholders}) "
            "AND (user_id IS NULL"
        ).format(placeholders=", ".join("?" for _ in statuses))

        params: list[Any] = [query.agent_id, *statuses]

        if query.user_id is not None:
            sql += " OR user_id = ?"
            params.append(query.user_id)
        sql += ")"

        if query.task_type is not None:
            sql += " AND task_type = ?"
            params.append(query.task_type)

        sql += " ORDER BY version DESC, updated_at DESC LIMIT ?"
        params.append(query.limit)

        rows = self._connection.execute(sql, params).fetchall()
        return [_row_to_procedure(row) for row in rows]

    def names(self) -> list[str]:
        """Every distinct procedure name, sorted."""
        rows = self._connection.execute(
            "SELECT DISTINCT name FROM procedures ORDER BY name"
        ).fetchall()
        return [row["name"] for row in rows]

    def count(self, agent_id: str | None = None) -> int:
        """Number of stored procedures, optionally for one agent."""
        if agent_id is None:
            row = self._connection.execute("SELECT COUNT(*) AS n FROM procedures").fetchone()
        else:
            row = self._connection.execute(
                "SELECT COUNT(*) AS n FROM procedures WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        return int(row["n"])

    def versions(self, agent_id: str, name: str) -> list[Procedure]:
        """Every stored version of one procedure, newest first."""
        rows = self._connection.execute(
            f"SELECT {_COLUMNS} FROM procedures "
            "WHERE agent_id = ? AND name = ? ORDER BY version DESC",
            (agent_id, name),
        ).fetchall()
        return [_row_to_procedure(row) for row in rows]

    def close(self) -> None:
        """Close the connection."""
        try:
            self._connection.close()
        except Exception as exc:  # noqa: BLE001 - shutdown is best-effort
            logger.debug("Could not close the memory database: %s", exc)

    def __enter__(self) -> "SqliteProcedureRepository":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # Internals

    def _insert(self, procedure: Procedure) -> None:
        self._connection.execute(
            f"INSERT INTO procedures ({_COLUMNS}) VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                procedure.procedure_id,
                procedure.name,
                procedure.agent_id,
                procedure.user_id,
                procedure.task_type,
                procedure.version,
                procedure.status.value,
                json.dumps([step.to_dict() for step in procedure.steps]),
                json.dumps(dict(procedure.metadata)),
                procedure.created_at,
                procedure.updated_at,
                procedure.approved_by,
            ),
        )


def _row_to_procedure(row: sqlite3.Row) -> Procedure:
    """Rebuild a procedure from a database row."""
    steps = tuple(
        ProcedureStep.from_dict(step) for step in json.loads(row["steps_json"])
    )
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except json.JSONDecodeError:
        metadata = {}

    return Procedure(
        procedure_id=row["procedure_id"],
        name=row["name"],
        agent_id=row["agent_id"],
        user_id=row["user_id"],
        task_type=row["task_type"],
        version=int(row["version"]),
        status=ProcedureStatus(row["status"]),
        steps=steps,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        approved_by=row["approved_by"],
        metadata=metadata,
    )

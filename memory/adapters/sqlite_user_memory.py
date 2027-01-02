"""User-scoped note memory.

This replaces the single global ``user_memory.json`` that both
``Session._load_memory`` and ``tools/builtin/memory.py`` read and wrote. That file
had **no user scoping**: one user's notes were injected into every agent's system
prompt, for every user, in a framework that handles patient data.

The store is deliberately simple — a directory of JSON files keyed by a hash of
the scope — because it holds free-form notes, not procedures. Procedures live in
:mod:`memory.repository`, where they get versioning and approval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# Per-path write locks prevent concurrent threads from racing on the same
# scope file; unique temp files prevent collisions across processes too.
_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_for_path(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock

#: Sub-directory of the data dir holding one file per scope.
DIRECTORY_NAME = "user_memory"

#: Cap on stored notes per scope, so a runaway agent cannot grow without bound.
MAX_ENTRIES = 200


def _scope_key(user_id: str | None, agent_id: str | None = None) -> str:
    """A filesystem-safe key for one scope.

    A hash rather than the raw id: user ids can contain path separators, and the
    file name should not leak an identifier.
    """
    raw = f"{user_id or 'anonymous'}|{agent_id or '*'}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class ScopedUserMemory:
    """Free-form notes, scoped to one user and optionally one agent.

    Args:
        root: Directory holding the scope files. Defaults to
            ``data/user_memory`` under the process working directory.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self._root = Path(root) if root is not None else Path("data") / DIRECTORY_NAME

    def path_for(self, user_id: str | None, agent_id: str | None = None) -> Path:
        """Where a scope's notes live."""
        return self._root / f"{_scope_key(user_id, agent_id)}.json"

    # Reads

    def load(self, user_id: str | None, agent_id: str | None = None) -> dict[str, str]:
        """Return the notes stored for a scope."""
        path = self.path_for(user_id, agent_id)
        if not path.exists():
            return {}

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - corrupt file must not break a turn
            logger.warning("Ignoring unreadable user memory: %s", exc)
            return {}

        entries = payload.get("entries", {}) if isinstance(payload, dict) else {}
        return {str(k): str(v) for k, v in entries.items()} if isinstance(entries, dict) else {}

    def render(self, user_id: str | None, agent_id: str | None = None) -> str | None:
        """Render a scope's notes as a prompt fragment, or None when empty."""
        notes = self.load(user_id, agent_id)
        if not notes:
            return None

        lines = ["User preferences and notes:"]
        lines.extend(f"- {key}: {value}" for key, value in sorted(notes.items()))
        return "\n".join(lines)

    # Writes

    def set(
        self, user_id: str | None, key: str, value: str, agent_id: str | None = None
    ) -> None:
        """Store one note for a scope."""
        path = self.path_for(user_id, agent_id)
        with _lock_for_path(path):
            notes = self.load(user_id, agent_id)
            notes[key] = value
            if len(notes) > MAX_ENTRIES:
                # Drop the oldest insertion, which dict order preserves.
                for stale in list(notes)[: len(notes) - MAX_ENTRIES]:
                    notes.pop(stale, None)
            self._write_unlocked(path, notes)

    def delete(self, user_id: str | None, key: str, agent_id: str | None = None) -> bool:
        """Delete one note. Returns whether it existed."""
        path = self.path_for(user_id, agent_id)
        with _lock_for_path(path):
            notes = self.load(user_id, agent_id)
            if key not in notes:
                return False
            del notes[key]
            self._write_unlocked(path, notes)
            return True

    def clear(self, user_id: str | None, agent_id: str | None = None) -> int:
        """Delete every note in a scope. Returns the count removed."""
        path = self.path_for(user_id, agent_id)
        with _lock_for_path(path):
            notes = self.load(user_id, agent_id)
            self._write_unlocked(path, {})
            return len(notes)

    def _write(
        self, user_id: str | None, notes: dict[str, str], agent_id: str | None
    ) -> None:
        path = self.path_for(user_id, agent_id)
        with _lock_for_path(path):
            self._write_unlocked(path, notes)

    @staticmethod
    def _write_unlocked(path: Path, notes: dict[str, str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"entries": notes}, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.stem}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

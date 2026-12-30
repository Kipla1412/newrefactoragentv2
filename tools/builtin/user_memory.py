"""User-scoped memory tool backed by ``ScopedUserMemory`` for the PHA Health Coach.

Unlike the legacy global ``memory`` tool, every read/write is isolated by
``user_id`` (and optional ``agent_id``) so goals and preferences cannot leak
across users.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from config.config import Config
from config.loader import get_data_dir
from memory.adapters.sqlite_user_memory import DIRECTORY_NAME, ScopedUserMemory
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult


class UserScopedMemoryParams(BaseModel):
    action: str = Field(
        ...,
        description="Action: 'set', 'get', 'delete', 'list', or 'clear'",
    )
    key: str | None = Field(
        default=None,
        description="Preference or goal key (required for set, get, delete)",
    )
    value: str | None = Field(
        default=None,
        description="Value to store (required for set)",
    )
    user_id: str | None = Field(
        default=None,
        description="User scope id. Defaults to the bound session user when available.",
    )


class UserScopedMemoryTool(Tool):
    """Store and retrieve per-user coaching goals, habits, and preferences."""

    name = "pha_user_memory"
    description = (
        "Store and retrieve user-scoped health coaching goals, habits, barriers, "
        "and preferences. Strictly isolated per user."
    )
    kind = ToolKind.MEMORY
    schema = UserScopedMemoryParams

    def __init__(
        self,
        config: Config,
        *,
        store: ScopedUserMemory | None = None,
        bound_user_id: str | None = None,
        agent_id: str = "pha_health_coach",
    ) -> None:
        super().__init__(config)
        self._store = store or ScopedUserMemory(get_data_dir() / DIRECTORY_NAME)
        self.bound_user_id = bound_user_id
        self.agent_id = agent_id

    def _effective_user(self, requested: str | None) -> str | None:
        # When bound to an authenticated session, the session user always wins
        # so the model cannot read or write another user's scope.
        return self.bound_user_id if self.bound_user_id else requested

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = UserScopedMemoryParams(**invocation.params)
        action = params.action.strip().lower()
        user_id = self._effective_user(params.user_id)

        if not user_id:
            return ToolResult.error_result(
                "A user_id scope is required for pha_user_memory."
            )

        if action == "set":
            if not params.key or params.value is None:
                return ToolResult.error_result(
                    "`key` and `value` are required for 'set'."
                )
            self._store.set(user_id, params.key, params.value, agent_id=self.agent_id)
            return ToolResult.success_result(
                f"Saved coaching note '{params.key}'.",
                metadata={"action": "set", "key": params.key},
            )

        if action == "get":
            if not params.key:
                return ToolResult.error_result("`key` is required for 'get'.")
            notes = self._store.load(user_id, agent_id=self.agent_id)
            if params.key not in notes:
                return ToolResult.success_result(
                    f"No coaching note found for '{params.key}'.",
                    metadata={"found": False, "key": params.key},
                )
            return ToolResult.success_result(
                f"{params.key}: {notes[params.key]}",
                metadata={"found": True, "key": params.key, "value": notes[params.key]},
            )

        if action == "delete":
            if not params.key:
                return ToolResult.error_result("`key` is required for 'delete'.")
            deleted = self._store.delete(user_id, params.key, agent_id=self.agent_id)
            return ToolResult.success_result(
                f"Deleted '{params.key}'." if deleted else f"No coaching note found for '{params.key}'.",
                metadata={"deleted": deleted, "key": params.key},
            )

        if action == "list":
            notes = self._store.load(user_id, agent_id=self.agent_id)
            if not notes:
                return ToolResult.success_result(
                    "No coaching notes stored for this user.",
                    metadata={"found": False, "count": 0},
                )
            lines = [f"- {key}: {value}" for key, value in sorted(notes.items())]
            return ToolResult.success_result(
                "\n".join(lines),
                metadata={"found": True, "count": len(notes)},
            )

        if action == "clear":
            removed = self._store.clear(user_id, agent_id=self.agent_id)
            return ToolResult.success_result(
                f"Cleared {removed} coaching note(s).",
                metadata={"removed": removed},
            )

        return ToolResult.error_result(f"Unknown action: {params.action}")

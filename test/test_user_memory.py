"""User-scoped note memory.

The regression this covers: ``Session._load_memory`` and the builtin ``memory``
tool both used one global ``data/user_memory.json``, so a note written by one user
was injected into every agent's prompt, for every user.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memory.adapters.sqlite_user_memory import ScopedUserMemory


@pytest.fixture
def store(tmp_path):
    return ScopedUserMemory(tmp_path / "user_memory")


class TestScoping:
    def test_a_note_is_only_visible_to_its_owner(self, store):
        store.set("alice", "tone", "prefers short answers")

        assert store.load("alice") == {"tone": "prefers short answers"}
        assert store.load("bob") == {}

    def test_rendering_gives_a_prompt_fragment(self, store):
        store.set("alice", "tone", "brief")

        assert store.render("alice") == "User preferences and notes:\n- tone: brief"

    def test_an_empty_scope_renders_nothing(self, store):
        assert store.render("nobody") is None

    def test_scope_files_do_not_leak_the_identifier(self, store, tmp_path):
        store.set("alice", "k", "v")

        names = [p.name for p in (tmp_path / "user_memory").iterdir()]
        assert names
        assert all("alice" not in name for name in names), (
            "the file name must not expose a user id"
        )

    def test_an_anonymous_scope_is_still_isolated(self, store):
        store.set(None, "k", "anonymous value")

        assert store.load(None) == {"k": "anonymous value"}
        assert store.load("alice") == {}

    def test_agents_can_be_scoped_too(self, store):
        store.set("alice", "k", "for ehr", agent_id="ehr")
        store.set("alice", "k", "for intake", agent_id="intake")

        assert store.load("alice", "ehr") == {"k": "for ehr"}
        assert store.load("alice", "intake") == {"k": "for intake"}


class TestOperations:
    def test_delete_reports_whether_it_existed(self, store):
        store.set("alice", "k", "v")

        assert store.delete("alice", "k") is True
        assert store.delete("alice", "k") is False

    def test_clear_returns_the_count(self, store):
        store.set("alice", "a", "1")
        store.set("alice", "b", "2")

        assert store.clear("alice") == 2
        assert store.load("alice") == {}

    def test_a_corrupt_file_does_not_raise(self, store, tmp_path):
        path = store.path_for("alice")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json", encoding="utf-8")

        assert store.load("alice") == {}
        assert store.render("alice") is None

    def test_writes_are_atomic(self, store, tmp_path):
        store.set("alice", "k", "v")

        leftovers = list((tmp_path / "user_memory").glob("*.tmp"))
        assert leftovers == []

    def test_the_entry_count_is_capped(self, store):
        from memory.adapters.sqlite_user_memory import MAX_ENTRIES

        for index in range(MAX_ENTRIES + 5):
            store.set("alice", f"k{index}", "v")

        assert len(store.load("alice")) == MAX_ENTRIES

    def test_concurrent_writes_preserve_all_entries_and_leave_no_tmp(self, store, tmp_path):
        from concurrent.futures import ThreadPoolExecutor

        def write_one(i: int) -> None:
            store.set("alice", f"goal_{i}", f"value_{i}", agent_id="pha_health_coach")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write_one, range(40)))

        loaded = store.load("alice", agent_id="pha_health_coach")
        assert len(loaded) == 40
        assert loaded["goal_0"] == "value_0"
        assert loaded["goal_39"] == "value_39"
        assert list((tmp_path / "user_memory").glob("*.tmp")) == []


class TestPHAAgentScopeIntegration:
    def _patch_data_dir(self, monkeypatch, tmp_path: Path) -> Path:
        data_dir = tmp_path / "data"
        monkeypatch.setattr("agent.session.get_data_dir", lambda: data_dir)
        monkeypatch.setattr("tools.builtin.user_memory.get_data_dir", lambda: data_dir)
        return data_dir

    def test_save_and_retrieve_under_same_health_coach_scope(self, monkeypatch, tmp_path):
        import asyncio
        from agent.session import Session
        from config.config import Config
        from tools.base import ToolInvocation
        from tools.builtin.user_memory import UserScopedMemoryTool

        self._patch_data_dir(monkeypatch, tmp_path)
        tool = UserScopedMemoryTool(Config(), bound_user_id="alice")
        res = asyncio.run(
            tool.execute(
                ToolInvocation(
                    params={"action": "set", "key": "goal_sleep", "value": "7.5h nightly"},
                    cwd=tmp_path,
                )
            )
        )
        assert res.success

        session = Session(Config())
        session.metadata["user_id"] = "alice"
        loaded = session._load_memory(agent_id="pha_health_coach")
        assert loaded is not None
        assert "goal_sleep: 7.5h nightly" in loaded

    def test_new_health_coach_session_auto_loads_memory_into_prompt(self, monkeypatch, tmp_path):
        import asyncio
        from unittest.mock import MagicMock
        from agent.events import AgentEvent
        from config.config import Config
        from customagents.phaagent.health_coach_agent import PHAHealthCoachAgent
        from customagents.phaagent.phaagent import PHASpecialistSessionProvider
        from tools.base import ToolInvocation
        from tools.builtin.user_memory import UserScopedMemoryTool

        self._patch_data_dir(monkeypatch, tmp_path)
        writer = UserScopedMemoryTool(Config(), bound_user_id="alice")
        asyncio.run(
            writer.execute(
                ToolInvocation(
                    params={"action": "set", "key": "pref_walk", "value": "evening 20m walk"},
                    cwd=tmp_path,
                )
            )
        )

        parent = MagicMock()
        parent.metadata = {"user_id": "alice"}
        parent.auth_token = None

        provider = PHASpecialistSessionProvider()
        child = asyncio.run(provider.create(parent, Config(), agent_name="pha_health_coach"))
        try:
            assert child.metadata["memory_agent_id"] == "pha_health_coach"
            assert "pref_walk: evening 20m walk" in (
                child.context_manager._default_system_prompt or ""
            )

            coach = PHAHealthCoachAgent(Config(), session=child)

            async def fake_loop():
                yield AgentEvent.text_complete("ok", agent="pha_health_coach")

            coach._agentic_loop = fake_loop

            async def run_once():
                return [ev async for ev in coach.run("Check in on my walk")]

            asyncio.run(run_once())
            sys_prompt = child.context_manager.build_system_prompt() or ""
            assert "pref_walk: evening 20m walk" in sys_prompt
        finally:
            asyncio.run(provider.close(child))

    def test_memory_isolated_between_users_and_agent_scopes(self, monkeypatch, tmp_path):
        import asyncio
        from unittest.mock import MagicMock
        from config.config import Config
        from customagents.phaagent.phaagent import PHASpecialistSessionProvider

        data_dir = self._patch_data_dir(monkeypatch, tmp_path)
        store = ScopedUserMemory(data_dir / "user_memory")
        store.set("alice", "goal_steps", "9000", agent_id="pha_health_coach")
        store.set("alice", "lab_note", "private-domain-note", agent_id="pha_domain_expert")
        store.set(None, "anon_note", "must-not-leak", agent_id="pha_health_coach")

        provider = PHASpecialistSessionProvider()

        bob_parent = MagicMock(metadata={"user_id": "bob"}, auth_token=None)
        bob_hc = asyncio.run(provider.create(bob_parent, Config(), agent_name="pha_health_coach"))
        alice_parent = MagicMock(metadata={"user_id": "alice"}, auth_token=None)
        alice_de = asyncio.run(provider.create(alice_parent, Config(), agent_name="pha_domain_expert"))
        alice_ds = asyncio.run(provider.create(alice_parent, Config(), agent_name="pha_data_science"))
        alice_hc = asyncio.run(provider.create(alice_parent, Config(), agent_name="pha_health_coach"))
        try:
            assert "9000" not in (bob_hc.context_manager._default_system_prompt or "")
            assert "9000" not in (alice_de.context_manager._default_system_prompt or "")
            assert "9000" not in (alice_ds.context_manager._default_system_prompt or "")
            assert "private-domain-note" in (alice_de.context_manager._default_system_prompt or "")
            assert "private-domain-note" not in (alice_hc.context_manager._default_system_prompt or "")
            assert "goal_steps: 9000" in (alice_hc.context_manager._default_system_prompt or "")
            assert "must-not-leak" not in (bob_hc.context_manager._default_system_prompt or "")
        finally:
            for child in (bob_hc, alice_de, alice_ds, alice_hc):
                asyncio.run(provider.close(child))

    def test_missing_user_id_fails_closed_and_clears_stale_binding(self, monkeypatch, tmp_path):
        from agent.session import Session
        from config.config import Config
        from customagents.phaagent.health_coach_agent import PHAHealthCoachAgent

        data_dir = self._patch_data_dir(monkeypatch, tmp_path)
        store = ScopedUserMemory(data_dir / "user_memory")
        store.set(None, "anon_secret", "should-never-load", agent_id="pha_health_coach")
        store.set(None, "wildcard_secret", "should-never-load")

        session = Session(Config())
        session.metadata["memory_agent_id"] = "pha_health_coach"
        assert session._load_memory() is None
        session.metadata["user_id"] = "   "
        assert session._load_memory() is None

        coach = PHAHealthCoachAgent(Config(), session=session)
        tool = session.tool_registry.get("pha_user_memory")
        tool.bound_user_id = "stale-alice"
        coach._prepare_session_tools()
        assert tool.bound_user_id is None
        assert coach._load_user_memory_for_prompt() is None

    def test_repeated_retrieval_creates_no_duplicate_entries(self, monkeypatch, tmp_path):
        from agent.session import Session
        from config.config import Config

        data_dir = self._patch_data_dir(monkeypatch, tmp_path)
        store = ScopedUserMemory(data_dir / "user_memory")
        store.set("alice", "goal_hydration", "2L daily", agent_id="pha_health_coach")

        session = Session(Config())
        session.metadata["user_id"] = "alice"
        first = session._load_memory(agent_id="pha_health_coach")
        second = session._load_memory(agent_id="pha_health_coach")
        assert first == second
        assert store.load("alice", agent_id="pha_health_coach") == {
            "goal_hydration": "2L daily"
        }

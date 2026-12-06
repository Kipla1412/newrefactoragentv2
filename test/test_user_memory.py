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

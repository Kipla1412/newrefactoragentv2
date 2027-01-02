"""Unit and security regression tests for the local PHA built-in tools."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from config.config import Config
from memory.adapters.sqlite_user_memory import ScopedUserMemory
from tools.base import ToolInvocation
from tools.builtin.python_analysis import (
    DEFAULT_FILE_SIZE_LIMIT_BYTES,
    DEFAULT_MEMORY_LIMIT_BYTES,
    DEFAULT_NOFILE_LIMIT,
    MAX_CODE_CHARS,
    MAX_OUTPUT_CHARS,
    PythonAnalysisTool,
    _run_isolated_process,
    _scrubbed_env,
    validate_analysis_code,
)
from tools.builtin.user_memory import UserScopedMemoryTool
from tools.builtin.web_search import (
    DEFAULT_HEALTH_DOMAINS,
    TavilySearchBackend,
    WebSearchTool,
    detect_phi_in_query,
)


def test_python_analysis_computes_stats_over_data(tmp_path: Path):
    tool = PythonAnalysisTool(Config())
    code = (
        "import statistics\n"
        "steps = [row['steps'] for row in DATA]\n"
        "print(f'mean={statistics.mean(steps):.1f}, n={len(steps)}')\n"
    )
    data = [{"day": "2026-12-01", "steps": 6000}, {"day": "2026-12-02", "steps": 10000}]
    result = asyncio.run(tool.execute(ToolInvocation(params={"code": code, "data": data}, cwd=tmp_path)))
    assert result.success
    assert "mean=8000.0, n=2" in result.output
    assert "isolation_level" in result.metadata
    assert isinstance(result.metadata["os_isolated"], bool)


def test_python_analysis_supports_numpy_and_pandas(tmp_path: Path):
    tool = PythonAnalysisTool(Config())
    code = (
        "import numpy as np\n"
        "import pandas as pd\n"
        "df = pd.DataFrame(DATA)\n"
        "print(f'avg={np.mean(df[\"hrv\"]):.1f}, n={len(df)}')\n"
    )
    data = [{"day": "2026-12-01", "hrv": 50}, {"day": "2026-12-02", "hrv": 70}]
    result = asyncio.run(tool.execute(ToolInvocation(params={"code": code, "data": data}, cwd=tmp_path)))
    assert result.success, result.error
    assert "avg=60.0, n=2" in result.output


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\nprint(os.listdir('.'))",
        "from subprocess import run\nrun(['ls'])",
        "import socket",
        "eval('1+1')",
        "print((1).__class__)",
        "print(open('/etc/passwd').read())",
        "print(getattr(1, '__' + 'class' + '__'))",
        "import pandas as pd\npd.read_csv('/etc/passwd')",
        "import numpy as np\nnp.load('/etc/passwd')",
        "globals()",
        "locals()",
        "vars()",
        "x = 1" + "\n" * (MAX_CODE_CHARS + 1),
        "",
    ],
)
def test_python_analysis_rejects_unsafe_code(tmp_path: Path, bad_code: str):
    assert validate_analysis_code(bad_code)
    tool = PythonAnalysisTool(Config())
    result = asyncio.run(tool.execute(ToolInvocation(params={"code": bad_code}, cwd=tmp_path)))
    assert not result.success
    assert result.metadata["status"] == "rejected"


def test_runtime_isolation_blocks_file_read_and_write_even_without_ast_check(tmp_path: Path):
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("API_KEY=super-secret-value\n", encoding="utf-8")
    target_write = tmp_path / "pwned.txt"

    rc_read, out_read, err_read, timed_out = _run_isolated_process(
        code=f"print(open({str(secret_file)!r}).read())",
        data=None,
        timeout_seconds=5,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert not timed_out
    assert rc_read != 0
    assert "super-secret-value" not in out_read
    assert "NameError" in err_read or "PermissionError" in err_read

    rc_write, _, _, _ = _run_isolated_process(
        code=f"open({str(target_write)!r}, 'w').write('bad')",
        data=None,
        timeout_seconds=5,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert rc_write != 0
    assert not target_write.exists()


def test_runtime_isolation_blocks_getattr_subclass_open_and_env_leak(tmp_path: Path, monkeypatch):
    secret_file = tmp_path / "user_memory.json"
    secret_file.write_text('{"goal": "private-note"}', encoding="utf-8")
    monkeypatch.setenv("PHA_TEST_SECRET", "top-secret-token-123")

    # Confirm scrubbed env removes parent secrets.
    env = _scrubbed_env(str(tmp_path))
    assert "PHA_TEST_SECRET" not in env
    assert env["OPENBLAS_NUM_THREADS"] == "1"

    # Attempt runtime import + env read bypassing AST validation entirely.
    rc, out, err, timed_out = _run_isolated_process(
        code=(
            "import os\n"
            "print(os.environ.get('PHA_TEST_SECRET', 'MISSING'))\n"
        ),
        data=None,
        timeout_seconds=5,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert not timed_out
    assert rc != 0
    assert "top-secret-token-123" not in out
    assert "PermissionError" in err

    # Attempt socket / subprocess bypass ignoring AST check.
    for payload in ("import socket\nsocket.socket()", "import subprocess\nsubprocess.Popen(['id'])"):
        rc2, _, err2, _ = _run_isolated_process(
            code=payload,
            data=None,
            timeout_seconds=5,
            isolation_mode="restricted_subprocess",
            memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
            file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
            nofile_limit=DEFAULT_NOFILE_LIMIT,
        )
        assert rc2 != 0
        assert "PermissionError" in err2

    # Confirm audit hook blocks reading user_memory even via pre-existing _io module.
    rc3, out3, err3, _ = _run_isolated_process(
        code=(
            f"import math\n"
            f"open({str(secret_file)!r}).read()\n"
        ),
        data=None,
        timeout_seconds=5,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert rc3 != 0
    assert "private-note" not in out3

    # Verify audit hook catches real file access even via recursive __subclasses__() FileIO escape.
    rc4, out4, err4, _ = _run_isolated_process(
        code=(
            "def find_cls(cls, target):\n"
            "    for sub in cls.__subclasses__():\n"
            "        if sub.__name__ == target:\n"
            "            return sub\n"
            "        if sub.__name__ == 'type':\n"
            "            continue\n"
            "        hit = find_cls(sub, target)\n"
            "        if hit is not None:\n"
            "            return hit\n"
            "    return None\n"
            "file_io = find_cls(().__class__.__base__, 'FileIO')\n"
            f"print(file_io({str(secret_file)!r}).read())\n"
        ),
        data=None,
        timeout_seconds=5,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert rc4 != 0
    assert "private-note" not in out4
    assert "PermissionError" in err4

    # Verify audit hook blocks pandas.read_csv even when AST check is bypassed.
    rc5, out5, err5, _ = _run_isolated_process(
        code=f"import pandas as pd\nprint(pd.read_csv({str(secret_file)!r}))\n",
        data=None,
        timeout_seconds=10,
        isolation_mode="restricted_subprocess",
        memory_limit_bytes=DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes=DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit=DEFAULT_NOFILE_LIMIT,
    )
    assert rc5 != 0
    assert "private-note" not in out5
    assert "PermissionError" in err5


def test_python_analysis_enforces_memory_limit(tmp_path: Path):
    tool = PythonAnalysisTool(Config(), memory_limit_bytes=128 * 1024 * 1024)
    result = asyncio.run(
        tool.execute(
            ToolInvocation(
                params={"code": "buf = bytearray(256 * 1024 * 1024)\nprint(len(buf))"},
                cwd=tmp_path,
            )
        )
    )
    assert not result.success
    assert result.metadata["status"] == "failed"


def test_python_analysis_handles_timeout(tmp_path: Path):
    tool = PythonAnalysisTool(Config())
    code = "x = 0\nwhile True:\n    x += 1\n"
    result = asyncio.run(
        tool.execute(ToolInvocation(params={"code": code, "timeout_seconds": 1}, cwd=tmp_path))
    )
    assert not result.success
    assert result.metadata["status"] == "timeout"


def test_python_analysis_handles_nonzero_exit_and_truncates_output(tmp_path: Path):
    tool = PythonAnalysisTool(Config())
    fail_res = asyncio.run(
        tool.execute(ToolInvocation(params={"code": "raise ValueError('bad input')"}, cwd=tmp_path))
    )
    assert not fail_res.success
    assert "bad input" in (fail_res.error or "")

    big_res = asyncio.run(
        tool.execute(
            ToolInvocation(
                params={"code": f"print('x' * {MAX_OUTPUT_CHARS + 500})"},
                cwd=tmp_path,
            )
        )
    )
    assert big_res.success
    assert big_res.truncated is True
    assert "[truncated]" in big_res.output


def test_python_analysis_rejects_oversized_or_non_serializable_data(tmp_path: Path):
    tool = PythonAnalysisTool(Config())
    bad_json = asyncio.run(
        tool.execute(ToolInvocation(params={"code": "print(1)", "data": [object()]}, cwd=tmp_path))
    )
    assert not bad_json.success
    assert bad_json.metadata["status"] == "rejected"

    huge = ["a" * 1024 for _ in range(3000)]
    huge_res = asyncio.run(
        tool.execute(ToolInvocation(params={"code": "print(1)", "data": huge}, cwd=tmp_path))
    )
    assert not huge_res.success
    assert huge_res.metadata["status"] == "rejected"


def test_python_analysis_require_os_isolation_fails_closed_when_unavailable(tmp_path: Path, monkeypatch):
    tool = PythonAnalysisTool(
        Config(),
        require_os_isolation=True,
        isolation_mode="restricted_subprocess",
    )
    result = asyncio.run(
        tool.execute(ToolInvocation(params={"code": "print(1 + 1)"}, cwd=tmp_path))
    )
    assert not result.success
    assert result.metadata["status"] == "isolation_unavailable"
    assert result.metadata["os_isolated"] is False

    # Also honored via PHA_REQUIRE_OS_ISOLATION env var.
    monkeypatch.setenv("PHA_REQUIRE_OS_ISOLATION", "true")
    env_tool = PythonAnalysisTool(Config(), isolation_mode="restricted_subprocess")
    assert env_tool.require_os_isolation is True
    env_res = asyncio.run(
        env_tool.execute(ToolInvocation(params={"code": "print(1 + 1)"}, cwd=tmp_path))
    )
    assert not env_res.success
    assert env_res.metadata["status"] == "isolation_unavailable"


def test_web_search_formats_results_with_injected_backend(tmp_path: Path):
    def fake_search(query: str, max_results: int):
        assert query == "adult sleep guideline"
        return [
            {
                "title": "Random Blog",
                "href": "https://random-blog.example/sleep",
                "body": "Unverified tip.",
            },
            {
                "title": "CDC Sleep Basics",
                "href": "https://www.cdc.gov/sleep/about.html",
                "body": "Adults need 7 or more hours per night.",
            },
        ]

    tool = WebSearchTool(Config(), search_fn=fake_search)
    result = asyncio.run(
        tool.execute(ToolInvocation(params={"query": "adult sleep guideline"}, cwd=tmp_path))
    )
    assert result.success
    assert result.metadata["backend"] == "duckduckgo"
    assert result.metadata["count"] == 2
    assert result.metadata["authoritative_count"] == 1
    # Authoritative domain must be ranked first.
    assert result.metadata["results"][0]["url"] == "https://www.cdc.gov/sleep/about.html"
    assert result.metadata["results"][0]["authoritative"] is True
    assert "[authoritative]" in result.output


def test_web_search_validates_backend_and_requires_tavily_key(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported web search backend"):
        WebSearchTool(Config(), backend="typo_backend")

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        WebSearchTool(Config(), backend="tavily")

    # Auto falls back cleanly to duckduckgo when no Tavily key is set.
    auto_tool = WebSearchTool(Config(), backend="auto")
    assert auto_tool.backend_name == "duckduckgo"


def test_tavily_backend_reuses_client_and_passes_health_domains():
    calls: list[dict[str, object]] = []

    class FakeTavilyClient:
        def search(self, **kwargs):
            calls.append(kwargs)
            return {
                "results": [
                    {
                        "title": "NIH Sleep Info",
                        "url": "https://www.nih.gov/sleep",
                        "content": "Recommended 7-9 hours.",
                        "score": 0.94,
                    }
                ]
            }

    backend = TavilySearchBackend("fake-key", search_depth="basic", client=FakeTavilyClient())
    tool = WebSearchTool(Config(), search_backend=backend)
    res1 = asyncio.run(
        tool.execute(ToolInvocation(params={"query": "sleep duration adults"}, cwd=Path(".")))
    )
    res2 = asyncio.run(
        tool.execute(ToolInvocation(params={"query": "sleep hygiene"}, cwd=Path(".")))
    )
    assert res1.success and res2.success
    assert res1.metadata["backend"] == "tavily"
    assert res1.metadata["results"][0]["score"] == 0.94
    assert res1.metadata["results"][0]["authoritative"] is True
    assert len(calls) == 2
    assert calls[0]["include_domains"] == list(DEFAULT_HEALTH_DOMAINS)
    assert calls[0]["search_depth"] == "basic"


@pytest.mark.parametrize(
    "phi_query",
    [
        "cholesterol guidance for alice@example.com",
        "lab results SSN 123-45-6789",
        "patient phone 555-234-5678 insomnia",
        "MRN: AB12345 sleep apnea",
        "DOB 1980-05-12 blood pressure",
    ],
)
def test_web_search_blocks_outgoing_phi(tmp_path: Path, phi_query: str):
    called = False

    def spy_search(query: str, max_results: int):
        nonlocal called
        called = True
        return []

    assert detect_phi_in_query(phi_query)
    tool = WebSearchTool(Config(), search_fn=spy_search)
    result = asyncio.run(tool.execute(ToolInvocation(params={"query": phi_query}, cwd=tmp_path)))
    assert not result.success
    assert result.metadata["status"] == "blocked_phi"
    assert not called


def test_web_search_handles_empty_error_timeout_and_max_results(tmp_path: Path):
    tool_empty = WebSearchTool(Config(), search_fn=lambda q, n: [])
    blank = asyncio.run(tool_empty.execute(ToolInvocation(params={"query": "   "}, cwd=tmp_path)))
    assert not blank.success
    assert blank.metadata["status"] == "rejected"

    none_found = asyncio.run(
        tool_empty.execute(ToolInvocation(params={"query": "sleep guidelines"}, cwd=tmp_path))
    )
    assert none_found.success
    assert none_found.metadata["found"] is False

    def failing_search(query: str, max_results: int):
        raise RuntimeError("network down")

    tool_err = WebSearchTool(Config(), search_fn=failing_search)
    err = asyncio.run(tool_err.execute(ToolInvocation(params={"query": "sleep"}, cwd=tmp_path)))
    assert not err.success
    assert err.metadata["status"] == "failed"

    def slow_search(query: str, max_results: int):
        import time

        time.sleep(0.5)
        return []

    tool_slow = WebSearchTool(Config(), search_fn=slow_search, timeout_seconds=0.05)
    timeout = asyncio.run(tool_slow.execute(ToolInvocation(params={"query": "sleep"}, cwd=tmp_path)))
    assert not timeout.success
    assert timeout.metadata["status"] == "timeout"

    def many_search(query: str, max_results: int):
        return [
            {"title": f"Item {i}", "href": f"https://example.org/{i}", "body": "text"}
            for i in range(10)
        ]

    tool_cap = WebSearchTool(Config(), search_fn=many_search)
    capped = asyncio.run(
        tool_cap.execute(ToolInvocation(params={"query": "sleep", "max_results": 3}, cwd=tmp_path))
    )
    assert capped.success
    assert capped.metadata["count"] == 3


def test_user_scoped_memory_isolates_users_and_prefers_bound_user(tmp_path: Path):
    store = ScopedUserMemory(tmp_path / "user_memory")
    alice_tool = UserScopedMemoryTool(Config(), store=store, bound_user_id="alice")
    bob_tool = UserScopedMemoryTool(Config(), store=store, bound_user_id="bob")

    r_set = asyncio.run(
        alice_tool.execute(
            ToolInvocation(
                params={
                    "action": "set",
                    "key": "goal_steps",
                    "value": "8000",
                    "user_id": "bob",  # must be overridden by bound_user_id="alice"
                },
                cwd=tmp_path,
            )
        )
    )
    assert r_set.success

    alice_list = asyncio.run(
        alice_tool.execute(ToolInvocation(params={"action": "list"}, cwd=tmp_path))
    )
    bob_list = asyncio.run(
        bob_tool.execute(ToolInvocation(params={"action": "list"}, cwd=tmp_path))
    )
    assert "goal_steps: 8000" in alice_list.output
    assert bob_list.metadata["found"] is False


def test_user_scoped_memory_requires_user_id(tmp_path: Path):
    store = ScopedUserMemory(tmp_path / "user_memory")
    tool = UserScopedMemoryTool(Config(), store=store)
    result = asyncio.run(
        tool.execute(ToolInvocation(params={"action": "list"}, cwd=tmp_path))
    )
    assert not result.success

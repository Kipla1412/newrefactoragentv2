"""Hardened local Python execution tool for PHA Data Science analysis.

Security model (defense in depth — AST checks are **not** treated as a security
boundary):

1. **OS-level isolation (preferred):** When ``bwrap`` (bubblewrap) is installed
   and usable on the host, the script runs inside unprivileged user, mount, PID,
   IPC, UTS, and network namespaces (``--unshare-all``) with read-only mounts
   for only the Python runtime, an ephemeral tmpfs working directory, and **no**
   mount of the repository root, ``.env``, or ``data/user_memory/``.
2. **Restricted subprocess fallback (when ``bwrap`` is unavailable):**
   - Strictly scrubbed environment (zero inherited API keys / credentials).
   - Kernel resource limits via ``resource.setrlimit`` (CPU, virtual memory,
     max file size, max open FDs, zero core dumps).
   - Process-group isolation (``start_new_session=True`` + ``killpg`` on timeout).
   - JSON ``DATA`` delivered over ``stdin`` (not written to the working directory).
   - Pre-import of allowlisted analysis libraries, followed by an irremovable
     CPython PEP 578 ``sys.addaudithook`` blocking file writes, file reads
     outside Python's runtime prefix (no ``.env``, ``user_memory``, ``mlflow.db``,
     or ``/proc`` access), network calls, subprocess spawns, and disallowed imports.
   - Restricted ``__builtins__`` in the execution namespace.
3. **Fail-closed option:** Pass ``require_os_isolation=True`` to refuse execution
   whenever genuine OS namespace isolation (``bwrap``) is unavailable.
4. **AST pre-check (UX / defense in depth only):** Rejects obviously unsafe
   syntax early with clear error messages; never relied on alone.

Note on restricted functionality:
- ``DATA_PATH`` is intentionally ``None`` (data is supplied in-memory as ``DATA``)
  so analysis scripts do not need direct filesystem access.
- ``open()``, filesystem I/O helpers (e.g. ``pandas.read_csv``, ``numpy.load``),
  networking, subprocesses, and arbitrary imports are disabled.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config.config import Config
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult

MAX_OUTPUT_CHARS = 8000
MAX_CODE_CHARS = 20_000
MAX_DATA_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_TIMEOUT_SECONDS = 10
MAX_TIMEOUT_SECONDS = 30
DEFAULT_MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024  # 1 GiB virtual AS (numpy/pandas safe)
DEFAULT_FILE_SIZE_LIMIT_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_NOFILE_LIMIT = 64

ALLOWED_IMPORTS = frozenset({
    "collections",
    "csv",
    "datetime",
    "decimal",
    "functools",
    "itertools",
    "json",
    "math",
    "numpy",
    "pandas",
    "re",
    "statistics",
})

#: Pre-check blocklist (defense in depth only — NOT a security boundary).
BLOCKED_CALLS = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "memoryview",
    "object",
    "open",
    "setattr",
    "type",
    "vars",
})

#: Library attribute names that perform filesystem I/O or dynamic code evaluation.
BLOCKED_ATTRIBUTES = frozenset({
    "eval",
    "fromfile",
    "genfromtxt",
    "load",
    "loadtxt",
    "query",
    "read_clipboard",
    "read_csv",
    "read_excel",
    "read_feather",
    "read_fwf",
    "read_hdf",
    "read_html",
    "read_json",
    "read_orc",
    "read_parquet",
    "read_pickle",
    "read_sas",
    "read_spss",
    "read_sql",
    "read_sql_query",
    "read_sql_table",
    "read_stata",
    "read_table",
    "read_xml",
    "save",
    "savetxt",
    "savez",
    "savez_compressed",
    "to_clipboard",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_hdf",
    "to_html",
    "to_json",
    "to_latex",
    "to_markdown",
    "to_orc",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "to_stata",
    "to_xml",
    "tofile",
})


class PythonAnalysisParams(BaseModel):
    code: str = Field(
        ...,
        description=(
            "Python code to execute for quantitative analysis. When `data` is "
            "supplied, it is delivered in-memory as `DATA` (`DATA_PATH` is `None`)."
        ),
    )
    data: dict[str, Any] | list[Any] | None = Field(
        default=None,
        description="Optional structured wearable/biomarker JSON data to analyze.",
    )
    timeout_seconds: int = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        ge=1,
        le=MAX_TIMEOUT_SECONDS,
        description="Maximum execution time in seconds (1-30).",
    )


def validate_analysis_code(code: str) -> list[str]:
    """Statically validate Python analysis code (defense in depth only).

    This helper provides fast, readable rejections for disallowed constructs,
    but is explicitly **not** a security boundary. Real enforcement happens
    via OS isolation (when available), scrubbed env, rlimits, and PEP 578
    audit hooks inside the isolated child process.
    """
    if not code or not code.strip():
        return ["Analysis code cannot be empty."]
    if len(code) > MAX_CODE_CHARS:
        return [f"Analysis code exceeds maximum length ({MAX_CODE_CHARS} characters)."]

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"Syntax error in analysis code: {exc.msg} (line {exc.lineno})"]

    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    errors.append(f"Disallowed import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                errors.append(f"Disallowed import from: '{module}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                errors.append(f"Disallowed dunder attribute access: '{node.attr}'")
            elif node.attr in BLOCKED_ATTRIBUTES:
                errors.append(f"Disallowed attribute access: '{node.attr}'")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_CALLS:
            errors.append(f"Disallowed symbol: '{node.id}'")
    return errors


def _extract_requested_imports(code: str) -> list[str]:
    """Collect allowlisted root module names referenced by valid syntax."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return []
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in ALLOWED_IMPORTS:
                    found.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in ALLOWED_IMPORTS:
                found.add(root)
    return sorted(found)


def _scrubbed_env(workdir: str) -> dict[str, str]:
    """Build a minimal environment containing zero inherited secrets."""
    return {
        "PATH": "",
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
    }


def _runtime_readonly_prefixes() -> list[str]:
    """Directories containing Python itself and installed site-packages."""
    candidates = {
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
    }
    resolved: list[str] = []
    for item in sorted(candidates):
        if item:
            p = Path(item).resolve()
            if p.exists():
                resolved.append(str(p))
    return resolved


def detect_isolation_mode() -> str:
    """Return ``'bubblewrap'`` if usable OS namespace isolation exists, else ``'restricted_subprocess'``."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return "restricted_subprocess"
    try:
        probe = subprocess.run(
            [
                bwrap,
                "--unshare-all",
                "--die-with-parent",
                "--ro-bind",
                "/usr",
                "/usr",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib64",
                "/lib64",
                "--symlink",
                "usr/bin",
                "/bin",
                "/bin/true",
            ],
            capture_output=True,
            timeout=3,
            check=False,
        )
        return "bubblewrap" if probe.returncode == 0 else "restricted_subprocess"
    except Exception:  # noqa: BLE001 - treat broken bwrap as unavailable
        return "restricted_subprocess"


def _build_bootstrap_script() -> str:
    """Trusted child bootstrap run via ``python -I -c`` reading envelope on stdin.

    Envelope JSON keys:
      - ``code``: user Python source string
      - ``data``: JSON value exposed as ``DATA`` (or ``None``)
      - ``preimport``: list of allowlisted module names to import before locking down
      - ``allowed_imports``: sorted allowlist for runtime import audit enforcement
      - ``readonly_prefixes``: runtime directories permitted for read-only loads
      - ``cpu_seconds``: CPU limit in seconds
      - ``memory_bytes``: virtual address space limit in bytes
      - ``fsize_bytes``: max created/modified file size in bytes
      - ``nofile``: max open file descriptors
    """
    return """
import builtins as _builtins
import json as _json
import os as _os
import resource as _resource
import sys as _sys

_raw = _sys.stdin.read()
_envelope = _json.loads(_raw)
_code = _envelope["code"]
_data = _envelope.get("data")
_allowed_imports = frozenset(_envelope["allowed_imports"])
_readonly_prefixes = tuple(_envelope["readonly_prefixes"])
_cpu_seconds = int(_envelope["cpu_seconds"])
_memory_bytes = int(_envelope["memory_bytes"])
_fsize_bytes = int(_envelope["fsize_bytes"])
_nofile = int(_envelope["nofile"])

# Pre-import requested allowlisted libraries before activating the audit lock
# so C-extension loading and runtime data discovery succeed cleanly.
_preimported = {}
for _mod in _envelope.get("preimport", ()):
    if _mod in _allowed_imports:
        _preimported[_mod] = __import__(_mod)

# Apply kernel resource limits (best-effort where the host enforces tighter caps).
for _res, _val in (
    (_resource.RLIMIT_CORE, (0, 0)),
    (_resource.RLIMIT_CPU, (_cpu_seconds, _cpu_seconds + 1)),
    (_resource.RLIMIT_FSIZE, (_fsize_bytes, _fsize_bytes)),
    (_resource.RLIMIT_NOFILE, (_nofile, _nofile)),
    (_resource.RLIMIT_AS, (_memory_bytes, _memory_bytes)),
):
    try:
        _cur_soft, _cur_hard = _resource.getrlimit(_res)
        _soft, _hard = _val
        if _cur_hard != _resource.RLIM_INFINITY:
            _soft = min(_soft, _cur_hard)
            _hard = min(_hard, _cur_hard)
        _resource.setrlimit(_res, (_soft, _hard))
    except (ValueError, OSError):
        pass

_BLOCKED_EVENT_PREFIXES = (
    "subprocess.",
    "socket.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "imaplib.",
    "poplib.",
    "ctypes.",
    "webbrowser.",
    "sqlite3.",
    "shutil.",
    "pty.",
    "winreg.",
)
_BLOCKED_EVENTS = frozenset({
    "os.system",
    "os.popen",
    "os.fork",
    "os.forkpty",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.kill",
    "os.killpg",
    "os.listdir",
    "os.scandir",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.mkdir",
    "os.makedirs",
    "os.rename",
    "os.replace",
    "os.link",
    "os.symlink",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.utime",
    "os.putenv",
    "os.unsetenv",
    "os.chdir",
    "os.chroot",
    "sys._getframe",
    "builtins.input",
})

def _make_audit_hook(_os_mod, _sys_mod, _readonly_prefixes, _allowed_imports):
    _realpath = _os_mod.path.realpath
    _sep = _os_mod.sep
    _write_flags = (
        _os_mod.O_WRONLY
        | _os_mod.O_RDWR
        | _os_mod.O_CREAT
        | _os_mod.O_TRUNC
        | _os_mod.O_APPEND
    )
    _modules = _sys_mod.modules

    def _is_under_readonly_runtime(_path):
        try:
            if isinstance(_path, bytes):
                _path = _path.decode("utf-8", errors="ignore")
            if not isinstance(_path, str):
                return False
            _abs = _realpath(_path)
            for _prefix in _readonly_prefixes:
                if _abs == _prefix or _abs.startswith(_prefix + _sep):
                    return True
            return False
        except Exception:
            return False

    def _audit_hook(_event, _args):
        if _event in _BLOCKED_EVENTS or _event.startswith(_BLOCKED_EVENT_PREFIXES):
            raise PermissionError(f"Sandbox blocked operation: {_event}")
        if _event == "open":
            _path = _args[0] if _args else None
            _mode = _args[1] if len(_args) > 1 else "r"
            _flags = _args[2] if len(_args) > 2 else 0
            _write_mode = isinstance(_mode, str) and any(_c in _mode for _c in ("w", "a", "x", "+"))
            _write_flag = isinstance(_flags, int) and bool(_flags & _write_flags)
            if _write_mode or _write_flag:
                raise PermissionError("Sandbox blocked file write")
            if not _is_under_readonly_runtime(_path):
                raise PermissionError("Sandbox blocked file read outside Python runtime")
        elif _event == "import":
            _name = _args[0] if _args else ""
            if isinstance(_name, str):
                _root = _name.split(".", 1)[0]
                if _root in _allowed_imports or _name in _modules:
                    return
                raise PermissionError(f"Sandbox blocked import: {_name}")

    return _audit_hook

_sys.addaudithook(_make_audit_hook(_os, _sys, _readonly_prefixes, _allowed_imports))
del _make_audit_hook

_REAL_IMPORT = _builtins.__import__
def _safe_import(_name, _globals=None, _locals=None, _fromlist=(), _level=0):
    _root = _name.split(".", 1)[0] if isinstance(_name, str) else ""
    if _root not in _allowed_imports:
        raise PermissionError(f"Sandbox blocked import: {_name}")
    return _REAL_IMPORT(_name, _globals, _locals, _fromlist, _level)

_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
    "float", "frozenset", "int", "isinstance", "issubclass", "iter", "len",
    "list", "map", "max", "min", "next", "pow", "print", "range", "reversed",
    "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "RuntimeError", "ArithmeticError", "OverflowError",
    "PermissionError", "StopIteration",
)
_safe_builtins = {
    _name: getattr(_builtins, _name)
    for _name in _SAFE_BUILTIN_NAMES
    if hasattr(_builtins, _name)
}
_safe_builtins["__import__"] = _safe_import
_safe_builtins["__build_class__"] = _builtins.__build_class__

_namespace = {
    "__builtins__": _safe_builtins,
    "__name__": "__analysis__",
    "DATA": _data,
    "DATA_PATH": None,
}
_namespace.update(_preimported)

# Drop references to sensitive bootstrap helpers before running user code.
del _raw, _envelope, _preimported, _builtins, _os, _resource, _sys, _json

exec(compile(_code, "<analysis>", "exec"), _namespace, _namespace)
"""


def _build_command(
    isolation_mode: str,
    bootstrap_code: str,
    workdir: Path,
    readonly_prefixes: list[str],
) -> list[str]:
    python_cmd = [sys.executable, "-I", "-c", bootstrap_code]
    if isolation_mode != "bubblewrap":
        return python_cmd

    bwrap = shutil.which("bwrap")
    if not bwrap:
        return python_cmd

    cmd: list[str] = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--tmpfs",
        "/tmp",
        "--bind",
        str(workdir),
        "/work",
        "--chdir",
        "/work",
        "--setenv",
        "HOME",
        "/work",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
    ]
    for prefix in readonly_prefixes:
        if not prefix.startswith("/usr"):
            cmd.extend(["--ro-bind", prefix, prefix])
    cmd.append("--")
    cmd.extend(python_cmd)
    return cmd


def _run_isolated_process(
    *,
    code: str,
    data: Any,
    timeout_seconds: int,
    isolation_mode: str,
    memory_limit_bytes: int,
    file_size_limit_bytes: int,
    nofile_limit: int,
    skip_ast_check: bool = False,
) -> tuple[int, str, str, bool]:
    """Execute code in the isolated child process and return ``(rc, stdout, stderr, timed_out)``.

    ``skip_ast_check`` is unused here (kept internal only for test clarity when
    testing the runtime isolation layer directly).
    """
    readonly_prefixes = _runtime_readonly_prefixes()
    envelope = json.dumps({
        "code": code,
        "data": data,
        "preimport": _extract_requested_imports(code),
        "allowed_imports": sorted(ALLOWED_IMPORTS),
        "readonly_prefixes": readonly_prefixes,
        "cpu_seconds": timeout_seconds,
        "memory_bytes": memory_limit_bytes,
        "fsize_bytes": file_size_limit_bytes,
        "nofile": nofile_limit,
    })

    bootstrap_code = _build_bootstrap_script()
    with tempfile.TemporaryDirectory(prefix="pha_ds_") as tmp:
        workdir = Path(tmp)
        cmd = _build_command(isolation_mode, bootstrap_code, workdir, readonly_prefixes)
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=_scrubbed_env(str(workdir)),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=envelope, timeout=timeout_seconds)
            return proc.returncode, stdout or "", stderr or "", False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            stdout, stderr = proc.communicate()
            return -9, stdout or "", stderr or "", True


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + "\n...[truncated]", True


class PythonAnalysisTool(Tool):
    """Execute quantitative Python scripts locally with layered isolation (no Modal)."""

    name = "pha_python_analysis"
    description = (
        "Run restricted Python code locally to analyze longitudinal wearable, "
        "sleep, activity, and biomarker time-series data. Input data is exposed "
        "in-memory as `DATA` (`DATA_PATH` is None; filesystem I/O and networking "
        "are blocked). Allowed imports: math, statistics, datetime, decimal, "
        "json, csv, collections, itertools, functools, re, numpy, pandas."
    )
    kind = ToolKind.READ
    schema = PythonAnalysisParams

    def __init__(
        self,
        config: Config,
        *,
        require_os_isolation: bool | None = None,
        memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
        file_size_limit_bytes: int = DEFAULT_FILE_SIZE_LIMIT_BYTES,
        nofile_limit: int = DEFAULT_NOFILE_LIMIT,
        isolation_mode: str | None = None,
    ) -> None:
        super().__init__(config)
        if require_os_isolation is None:
            raw_flag = os.environ.get("PHA_REQUIRE_OS_ISOLATION", "").strip().lower()
            require_os_isolation = raw_flag in {"1", "true", "yes", "on"}
        self.require_os_isolation = require_os_isolation
        self.memory_limit_bytes = memory_limit_bytes
        self.file_size_limit_bytes = file_size_limit_bytes
        self.nofile_limit = nofile_limit
        self._isolation_mode = isolation_mode

    def _get_isolation_mode(self) -> str:
        if self._isolation_mode is None:
            self._isolation_mode = detect_isolation_mode()
        return self._isolation_mode

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = PythonAnalysisParams(**invocation.params)

        errors = validate_analysis_code(params.code)
        if errors:
            return ToolResult.error_result(
                "Analysis code rejected by safety policy: " + "; ".join(errors),
                metadata={"status": "rejected", "errors": errors},
            )

        if params.data is not None:
            try:
                encoded_data = json.dumps(params.data)
            except (TypeError, ValueError) as exc:
                return ToolResult.error_result(
                    f"Analysis data is not JSON-serializable: {exc}",
                    metadata={"status": "rejected"},
                )
            if len(encoded_data.encode("utf-8")) > MAX_DATA_BYTES:
                return ToolResult.error_result(
                    f"Analysis data exceeds maximum size ({MAX_DATA_BYTES} bytes).",
                    metadata={"status": "rejected"},
                )

        mode = self._get_isolation_mode()
        os_isolated = mode == "bubblewrap"
        if self.require_os_isolation and not os_isolated:
            return ToolResult.error_result(
                "OS-level sandbox isolation (bubblewrap) is unavailable on this host.",
                metadata={
                    "status": "isolation_unavailable",
                    "isolation_level": mode,
                    "os_isolated": False,
                },
            )

        try:
            rc, raw_out, raw_err, timed_out = await asyncio.to_thread(
                _run_isolated_process,
                code=params.code,
                data=params.data,
                timeout_seconds=params.timeout_seconds,
                isolation_mode=mode,
                memory_limit_bytes=self.memory_limit_bytes,
                file_size_limit_bytes=self.file_size_limit_bytes,
                nofile_limit=self.nofile_limit,
            )
        except Exception as exc:  # noqa: BLE001 - return clean tool error
            return ToolResult.error_result(
                f"Analysis execution failed: {exc}",
                metadata={
                    "status": "failed",
                    "isolation_level": mode,
                    "os_isolated": os_isolated,
                },
            )

        stdout, out_truncated = _truncate(raw_out)
        stderr, err_truncated = _truncate(raw_err)
        truncated = out_truncated or err_truncated

        if timed_out:
            return ToolResult.error_result(
                f"Analysis timed out after {params.timeout_seconds}s",
                output=stdout,
                exit_code=rc,
                truncated=truncated,
                metadata={
                    "status": "timeout",
                    "timeout_seconds": params.timeout_seconds,
                    "isolation_level": mode,
                    "os_isolated": os_isolated,
                },
            )

        if rc != 0:
            return ToolResult.error_result(
                stderr.strip() or f"Script exited with status {rc}",
                output=stdout,
                exit_code=rc,
                truncated=truncated,
                metadata={
                    "status": "failed",
                    "isolation_level": mode,
                    "os_isolated": os_isolated,
                },
            )

        return ToolResult.success_result(
            stdout.strip() or "(no stdout output)",
            exit_code=rc,
            truncated=truncated,
            metadata={
                "status": "ok",
                "stderr": stderr.strip(),
                "isolation_level": mode,
                "os_isolated": os_isolated,
            },
        )

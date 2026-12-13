"""Shared Modal Sandbox runner for the endoscopy tools.

One place that knows how to get code and an image into a sandbox, run it, and bring
a result back. Every endo tool delegates here.

## File API verified against a live sandbox (modal 1.7.0)

The earlier version used ``with sb.open(path, "w") as f:``. That method **does not
exist** in modal 1.7.0; it was an older SDK API. Verified by introspecting a
running CPU sandbox:

    has open: False
    file methods: ['exec', 'filesystem', 'terminate']
    fs methods:   ['copy_from_local', 'copy_to_local', 'list_files',
                   'make_directory', 'read_bytes', 'read_text', 'remove',
                   'stat', 'watch', 'write_bytes', 'write_text']

Everything else in the original design is correct and is kept as-is:
``modal.App.lookup``, ``modal.Sandbox.create``, ``Volume.from_name``,
``Image.debian_slim(...).pip_install(...)`` and ``sb.exec(...)`` all work
**synchronously** — verified by actually running a task in a CPU sandbox
(``mkdir`` rc 0, script rc 0, ``result.json`` round-tripped).

So the replacement is mechanical: ``sb.filesystem.write_text`` /
``write_bytes`` / ``read_text`` / ``read_bytes`` in place of ``sb.open``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import modal

#: Default packages baked into the sandbox image.
#:
#: ``opencv-python-headless`` is included deliberately. ``ultralytics`` depends on
#: ``opencv-python``, whose ``cv2`` links against the desktop GL/X stack and fails
#: at import time in a slim container with
#: ``ImportError: libxcb.so.1: cannot open shared object file``. The headless build
#: has no GUI dependency, so the import works even where those libs are absent.
DEFAULT_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "numpy",
    "pillow",
    "opencv-python-headless",
)

#: System libraries the Python packages link against at import time.
#:
#: Belt and braces alongside the headless OpenCV build: ``libgl1`` and
#: ``libxcb1`` are what ``cv2`` and ``libgomp1`` is torch's OpenMP runtime.
#: ``debian_slim`` ships none of them.
DEFAULT_APT_PACKAGES: tuple[str, ...] = (
    "libgl1",
    "libglib2.0-0",
    "libxcb1",
    "libsm6",
    "libxext6",
    "libxrender1",
    "libgomp1",
)

WORKSPACE = "/workspace"


def run_in_modal_sandbox(
    script_code: str,
    image_path: str | Path | None = None,
    remote_image_name: str = "input.jpg",
    app_name: str = "endo-agent-sandbox",
    volume_name: str = "endo-weights",
    gpu: str | None = "T4",
    timeout_seconds: int = 180,
    pip_packages: list[str] | None = None,
    download_remote_path: str | None = None,
    download_local_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``script_code`` in an ephemeral Modal Sandbox and return its result.

    Args:
        script_code: Python source run as ``/workspace/run_task.py``. It must write
            ``/workspace/result.json``.
        image_path: Local image to upload, when the script needs one.
        remote_image_name: File name for the uploaded image.
        app_name: Modal app that owns the sandbox.
        volume_name: Persistent volume holding model weights, mounted at
            ``/weights``.
        gpu: GPU type, e.g. ``"T4"``. ``None`` omits the argument entirely so the
            sandbox runs on CPU — required on accounts without GPU billing, which
            reject ``gpu="T4"`` with "Please add a payment method".
        timeout_seconds: Sandbox lifetime.
        pip_packages: Packages to bake into the image.
        download_remote_path: File inside the sandbox to copy back.
        download_local_path: Where to write it locally.

    Returns:
        The parsed ``/workspace/result.json``.

    Raises:
        RuntimeError: If ``/workspace`` cannot be created, the script exits
            non-zero, or the image is missing.
    """
    packages = list(pip_packages or DEFAULT_PACKAGES)
    # Tools pass their own package list (ultralytics, torch, …), which would
    # otherwise drop the headless OpenCV build and bring back the libxcb import
    # failure. Enforce it centrally so no call site can reintroduce the bug.
    if "opencv-python-headless" not in packages:
        packages.append("opencv-python-headless")

    app = modal.App.lookup(app_name, create_if_missing=True)
    sandbox_image = modal.Image.debian_slim(python_version="3.11").apt_install(*DEFAULT_APT_PACKAGES).pip_install(*packages)
    weights_vol = modal.Volume.from_name(volume_name, create_if_missing=True)

    sandbox_kwargs: dict[str, Any] = {
        "app": app,
        "image": sandbox_image,
        "volumes": {"/weights": weights_vol},
        "timeout": timeout_seconds,
        "block_network": True,
    }
    # Only pass gpu when one was asked for: omitting it is how a CPU sandbox is
    # requested, and an explicit `None` would still be a GPU-shaped call.
    if gpu:
        sandbox_kwargs["gpu"] = gpu

    sb = modal.Sandbox.create(**sandbox_kwargs)
    try:
        mkdir_proc = sb.exec("mkdir", "-p", WORKSPACE)
        mkdir_proc.wait()
        if mkdir_proc.returncode != 0:
            raise RuntimeError(f"Failed creating {WORKSPACE}: {mkdir_proc.stderr.read()}")

        # modal 1.7.0: `sb.filesystem.*`, not `sb.open(...)`. Synchronous here.
        filesystem = sb.filesystem
        filesystem.write_text(script_code, f"{WORKSPACE}/run_task.py")

        if image_path is not None:
            local_image = Path(image_path)
            if not local_image.is_file():
                raise RuntimeError(f"Image not found: {local_image}")
            filesystem.write_bytes(
                local_image.read_bytes(), f"{WORKSPACE}/{remote_image_name}"
            )

        proc = sb.exec("python3", f"{WORKSPACE}/run_task.py")
        proc.wait()
        if proc.returncode != 0:
            err_text = proc.stderr.read()
            raise RuntimeError(
                f"Sandbox script failed (exit {proc.returncode}): {err_text}"
            )

        payload = json.loads(filesystem.read_text(f"{WORKSPACE}/result.json"))

        if download_remote_path and download_local_path:
            data = filesystem.read_bytes(download_remote_path)
            target = Path(download_local_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        return payload
    finally:
        sb.terminate()


async def run_in_modal_sandbox_async(
    script_code: str,
    image_path: str | Path | None = None,
    remote_image_name: str = "input.jpg",
    app_name: str = "endo-agent-sandbox",
    volume_name: str = "endo-weights",
    gpu: str | None = "T4",
    timeout_seconds: int = 180,
    pip_packages: list[str] | None = None,
    download_remote_path: str | None = None,
    download_local_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a sandbox task without blocking the caller's event loop.

    ``Tool.execute`` is async; the sandbox lifecycle blocks (``proc.wait()``), so it
    runs in a worker thread.

    Returns:
        The parsed ``/workspace/result.json``.
    """
    return await asyncio.to_thread(
        run_in_modal_sandbox,
        script_code,
        image_path=image_path,
        remote_image_name=remote_image_name,
        app_name=app_name,
        volume_name=volume_name,
        gpu=gpu,
        timeout_seconds=timeout_seconds,
        pip_packages=pip_packages,
        download_remote_path=download_remote_path,
        download_local_path=download_local_path,
    )

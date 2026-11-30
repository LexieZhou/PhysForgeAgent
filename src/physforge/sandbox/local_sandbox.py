"""Local subprocess sandbox — for trusted code in development and tests ONLY.

There is no filesystem or process isolation: code runs as the current user in a temporary
directory. Network isolation is enforced on macOS with ``sandbox-exec``; on other platforms
``network=False`` is refused. Never use this backend for solver-submitted code in a real run.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

from physforge.sandbox.base import (
    ExecResult,
    Sandbox,
    SandboxError,
    check_relative,
    decode,
    truncate,
)

_DENY_NETWORK_PROFILE = "(version 1)(allow default)(deny network*)"


class LocalSandbox(Sandbox):
    def __init__(self, *, network: bool, default_timeout_s: float = 120.0) -> None:
        super().__init__(network=network, default_timeout_s=default_timeout_s)
        self.python = sys.executable
        self._dir: Path | None = None
        if not network and not self.can_block_network():
            raise SandboxError(
                "LocalSandbox cannot enforce network=False on this platform (needs macOS "
                "sandbox-exec); use the docker or e2b backend"
            )

    @staticmethod
    def can_block_network() -> bool:
        return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None

    @property
    def workdir(self) -> Path:
        if self._dir is None:
            raise SandboxError("sandbox not started")
        return self._dir

    async def start(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="physforge-sbx-"))

    async def close(self) -> None:
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    async def run_command(self, argv: list[str], timeout_s: float | None = None) -> ExecResult:
        limit = self._timeout(timeout_s)
        full = argv if self.network else ["sandbox-exec", "-p", _DENY_NETWORK_PROFILE, *argv]
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.workdir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
        }
        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *full,
            cwd=self.workdir,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # own process group, so a timeout kills children too
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=limit)
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            out, err = await proc.communicate()
        return ExecResult(
            stdout=truncate(decode(out)),
            stderr=truncate(decode(err)),
            exit_code=proc.returncode if proc.returncode is not None else -1,
            duration_s=time.monotonic() - t0,
            timed_out=timed_out,
        )

    async def write_file(self, path: str, content: str | bytes) -> None:
        target = self.workdir / check_relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode() if isinstance(content, str) else content
        await asyncio.to_thread(target.write_bytes, data)

    async def read_file(self, path: str) -> bytes:
        target = self.workdir / check_relative(path)
        try:
            return await asyncio.to_thread(target.read_bytes)
        except FileNotFoundError as e:
            raise FileNotFoundError(path) from e

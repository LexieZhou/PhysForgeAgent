"""E2B sandbox (default backend, as in WorkGenesis).

Uses a custom template built from ``image/requirements.txt`` (see ``physforge.sandbox.build``).
``network=False`` maps to ``allow_internet_access=False``, which E2B implements as denying all
outbound traffic (``deny_out = ["0.0.0.0/0"]``).
"""

from __future__ import annotations

import contextlib
import os
import shlex
import time
from typing import Any

from physforge.sandbox.base import (
    ExecResult,
    Sandbox,
    SandboxError,
    check_relative,
    decode,
    timed_out_by_wrapper,
    timeout_argv,
    truncate,
)

WORKDIR = "/work"
SESSION_LIFETIME_S = 3600


class E2BSandbox(Sandbox):
    def __init__(
        self,
        *,
        network: bool,
        template: str,
        memory_mb: int | None = None,
        cpus: float | None = None,
        default_timeout_s: float = 120.0,
    ) -> None:
        super().__init__(network=network, default_timeout_s=default_timeout_s)
        self.template = template
        self.memory_mb = memory_mb
        self.cpus = cpus
        self._sbx: Any = None

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("E2B_API_KEY"))

    async def start(self) -> None:
        from e2b import AsyncSandbox

        try:
            self._sbx = await AsyncSandbox.create(
                template=self.template,
                timeout=SESSION_LIFETIME_S,
                allow_internet_access=self.network,
                envs={"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            await self._sbx.commands.run(f"mkdir -p {WORKDIR}", timeout=30)
        except Exception as e:
            raise SandboxError(f"could not start E2B sandbox from {self.template!r}: {e}") from e

    async def close(self) -> None:
        sbx, self._sbx = self._sbx, None
        if sbx is not None:
            with contextlib.suppress(Exception):
                await sbx.kill()

    def _require(self) -> Any:
        if self._sbx is None:
            raise SandboxError("sandbox not started")
        return self._sbx

    async def run_command(self, argv: list[str], timeout_s: float | None = None) -> ExecResult:
        from e2b import CommandExitException, TimeoutException

        sbx = self._require()
        limit = self._timeout(timeout_s)
        cmd = shlex.join(timeout_argv(argv, limit))
        t0 = time.monotonic()
        try:
            res = await sbx.commands.run(cmd, cwd=WORKDIR, timeout=limit + 15)
            exit_code, out, err = res.exit_code, res.stdout, res.stderr
        except CommandExitException as e:  # non-zero exit is not an error for us
            exit_code, out, err = e.exit_code, e.stdout, e.stderr
        except TimeoutException:
            return ExecResult("", "", -1, time.monotonic() - t0, timed_out=True)
        duration = time.monotonic() - t0
        return ExecResult(
            stdout=truncate(decode(out)),
            stderr=truncate(decode(err)),
            exit_code=exit_code,
            duration_s=duration,
            timed_out=timed_out_by_wrapper(exit_code, duration, limit),
        )

    async def write_file(self, path: str, content: str | bytes) -> None:
        await self._require().files.write(f"{WORKDIR}/{check_relative(path)}", content)

    async def read_file(self, path: str) -> bytes:
        from e2b import FileNotFoundException

        rel = check_relative(path)
        try:
            data = await self._require().files.read(f"{WORKDIR}/{rel}", format="bytes")
        except FileNotFoundException as e:
            raise FileNotFoundError(rel) from e
        return bytes(data)

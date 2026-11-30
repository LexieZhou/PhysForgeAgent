"""Sandbox interface shared by all backends.

A sandbox is a session with a working directory that persists across commands. Each
``run_python`` call is a fresh Python process (stateless between calls, like Stirrup's
``code_exec``); files written to the working directory persist for the session.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType
from typing import Self

MAX_OUTPUT_CHARS = 64_000
TRUNCATION_NOTE = "\n...[truncated {n} chars]...\n"


class SandboxError(RuntimeError):
    """The sandbox itself failed (could not start, lost connection, ...)."""


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def summary(self, tail: int = 2000) -> str:
        state = "timed out" if self.timed_out else f"exit {self.exit_code}"
        err = self.stderr[-tail:].strip()
        return f"{state} after {self.duration_s:.1f}s" + (f"; stderr:\n{err}" if err else "")


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head and tail of long output."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + TRUNCATION_NOTE.format(n=len(text) - limit) + text[-half:]


def decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


class Sandbox(ABC):
    """Abstract sandbox session. Use as ``async with backend(...) as sb:``."""

    python: str = "python3"

    def __init__(self, *, network: bool, default_timeout_s: float = 120.0) -> None:
        self.network = network
        self.default_timeout_s = default_timeout_s
        self._started = False

    # -- lifecycle ---------------------------------------------------------------------------

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    async def __aenter__(self) -> Self:
        await self.start()
        self._started = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._started = False
        await self.close()

    # -- primitives --------------------------------------------------------------------------

    @abstractmethod
    async def run_command(self, argv: list[str], timeout_s: float | None = None) -> ExecResult:
        """Run a command in the working directory with a hard timeout."""

    @abstractmethod
    async def write_file(self, path: str, content: str | bytes) -> None:
        """Write a file at ``path`` relative to the working directory."""

    @abstractmethod
    async def read_file(self, path: str) -> bytes:
        """Read a file at ``path`` relative to the working directory."""

    # -- helpers -----------------------------------------------------------------------------

    async def run_python(self, code: str, timeout_s: float | None = None) -> ExecResult:
        """Run ``code`` as a fresh Python process."""
        name = f"_snippet_{uuid.uuid4().hex[:12]}.py"
        await self.write_file(name, code)
        return await self.run_command([self.python, name], timeout_s)

    def _timeout(self, timeout_s: float | None) -> float:
        return self.default_timeout_s if timeout_s is None else timeout_s


def check_relative(path: str) -> str:
    """Reject absolute paths and parent traversal; all paths are relative to the workdir."""
    if not path or path.startswith("/") or any(part == ".." for part in path.split("/")):
        raise ValueError(f"sandbox paths must be relative without '..': {path!r}")
    return path


def timed_out_by_wrapper(exit_code: int, duration_s: float, timeout_s: float) -> bool:
    """Detect a kill by coreutils ``timeout -k`` (exit 124 on TERM, 137 on KILL)."""
    return exit_code in (124, 137) and duration_s >= 0.95 * timeout_s


def timeout_argv(argv: list[str], timeout_s: float) -> list[str]:
    """Wrap a command with coreutils ``timeout``: TERM at the limit, KILL 2s later."""
    return ["timeout", "-k", "2", f"{timeout_s:g}", *argv]

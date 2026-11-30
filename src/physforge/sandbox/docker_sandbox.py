"""Docker sandbox: one locked-down container per session.

The container runs ``sleep infinity`` as the non-root ``sandbox`` user with all capabilities
dropped, ``no-new-privileges``, a PID limit, CPU/memory limits and, when ``network=False``,
``network_mode="none"``. Commands are executed with ``docker exec`` under coreutils ``timeout``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import tarfile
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


class DockerSandbox(Sandbox):
    def __init__(
        self,
        *,
        network: bool,
        image: str,
        memory_mb: int = 2048,
        cpus: float = 2.0,
        default_timeout_s: float = 120.0,
    ) -> None:
        super().__init__(network=network, default_timeout_s=default_timeout_s)
        self.image = image
        self.memory_mb = memory_mb
        self.cpus = cpus
        self._client: Any = None
        self._container: Any = None

    @staticmethod
    def available() -> bool:
        """True if a Docker daemon is reachable."""
        try:
            import docker

            docker.from_env().ping()
            return True
        except Exception:
            return False

    async def start(self) -> None:
        import docker

        def _start() -> tuple[Any, Any]:
            client = docker.from_env()
            container = client.containers.run(
                self.image,
                command=["sleep", "infinity"],
                detach=True,
                auto_remove=True,
                user="sandbox",
                working_dir=WORKDIR,
                network_mode="bridge" if self.network else "none",
                mem_limit=f"{self.memory_mb}m",
                memswap_limit=f"{self.memory_mb}m",
                nano_cpus=int(self.cpus * 1e9),
                pids_limit=256,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                environment={"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return client, container

        try:
            self._client, self._container = await asyncio.to_thread(_start)
        except Exception as e:
            raise SandboxError(f"could not start docker sandbox from {self.image!r}: {e}") from e

    async def close(self) -> None:
        container, self._container = self._container, None
        if container is not None:
            with contextlib.suppress(Exception):  # already gone (auto_remove)
                await asyncio.to_thread(container.kill)

    def _require(self) -> Any:
        if self._container is None:
            raise SandboxError("sandbox not started")
        return self._container

    async def run_command(self, argv: list[str], timeout_s: float | None = None) -> ExecResult:
        container = self._require()
        limit = self._timeout(timeout_s)
        t0 = time.monotonic()
        try:
            res = await asyncio.wait_for(
                asyncio.to_thread(
                    container.exec_run, timeout_argv(argv, limit), demux=True, workdir=WORKDIR
                ),
                timeout=limit + 15,
            )
        except TimeoutError as e:
            raise SandboxError("docker exec did not return after the timeout") from e
        duration = time.monotonic() - t0
        out, err = res.output if res.output else (None, None)
        return ExecResult(
            stdout=truncate(decode(out)),
            stderr=truncate(decode(err)),
            exit_code=res.exit_code,
            duration_s=duration,
            timed_out=timed_out_by_wrapper(res.exit_code, duration, limit),
        )

    async def write_file(self, path: str, content: str | bytes) -> None:
        container = self._require()
        rel = check_relative(path)
        data = content.encode() if isinstance(content, str) else content
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mode = 0o644
            info.uid = info.gid = 1000
            tar.addfile(info, io.BytesIO(data))
        buf.seek(0)
        ok = await asyncio.to_thread(container.put_archive, WORKDIR, buf.getvalue())
        if not ok:
            raise SandboxError(f"failed to write {rel} into the container")

    async def read_file(self, path: str) -> bytes:
        container = self._require()
        rel = check_relative(path)

        def _read() -> bytes:
            try:
                stream, _ = container.get_archive(f"{WORKDIR}/{rel}")
            except Exception as e:
                raise FileNotFoundError(rel) from e
            raw = b"".join(stream)
            with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
                member = tar.next()
                if member is None:
                    raise FileNotFoundError(rel)
                f = tar.extractfile(member)
                if f is None:
                    raise FileNotFoundError(rel)
                return f.read()

        return await asyncio.to_thread(_read)

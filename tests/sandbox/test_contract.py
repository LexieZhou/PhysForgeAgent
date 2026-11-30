"""Contract every sandbox backend must satisfy."""

from __future__ import annotations

import pytest

from physforge.config import SandboxConfig
from physforge.sandbox import SandboxError, create_sandbox
from physforge.sandbox.base import MAX_OUTPUT_CHARS, truncate
from tests.sandbox.backends import BACKENDS, make_sandbox

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


async def test_runs_python(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        res = await sb.run_python("print(6 * 7)")
    assert res.ok, res.summary()
    assert res.stdout.strip() == "42"


async def test_exception_gives_nonzero_exit_and_traceback(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        res = await sb.run_python("raise ValueError('boom')")
    assert res.exit_code != 0 and not res.timed_out
    assert "ValueError: boom" in res.stderr


async def test_timeout_kills_runaway_code(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        res = await sb.run_python("while True:\n    pass\n", timeout_s=2)
    assert res.timed_out
    assert not res.ok
    assert res.duration_s < 15


async def test_network_blocked_when_disabled(backend: str) -> None:
    code = (
        "import urllib.request\n"
        "try:\n"
        "    urllib.request.urlopen('http://example.com', timeout=5)\n"
        "    print('REACHABLE')\n"
        "except Exception as e:\n"
        "    print('BLOCKED', type(e).__name__)\n"
    )
    async with make_sandbox(backend, network=False) as sb:
        res = await sb.run_python(code, timeout_s=30)
    assert res.ok, res.summary()
    assert "BLOCKED" in res.stdout


async def test_file_roundtrip_and_persistence(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        await sb.write_file("data/input.txt", "hello")
        await sb.write_file("blob.bin", bytes(range(256)))
        res = await sb.run_python(
            "s = open('data/input.txt').read()\nopen('out.txt', 'w').write(s.upper())\n"
        )
        assert res.ok, res.summary()
        assert await sb.read_file("out.txt") == b"HELLO"
        assert await sb.read_file("blob.bin") == bytes(range(256))


async def test_missing_file_raises(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        with pytest.raises(FileNotFoundError):
            await sb.read_file("nope.txt")


async def test_rejects_paths_outside_workdir(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        for bad in ("/etc/passwd", "../escape.txt", "a/../../b"):
            with pytest.raises(ValueError):
                await sb.write_file(bad, "x")


async def test_scientific_stack_available(backend: str) -> None:
    code = "import numpy, scipy, sympy, mpmath, networkx\nprint('ok')"
    async with make_sandbox(backend) as sb:
        res = await sb.run_python(code, timeout_s=60)
    assert res.ok, res.summary()


async def test_large_output_truncated(backend: str) -> None:
    async with make_sandbox(backend) as sb:
        res = await sb.run_python(f"print('x' * {MAX_OUTPUT_CHARS * 3})")
    assert res.ok
    assert len(res.stdout) < MAX_OUTPUT_CHARS + 200
    assert "truncated" in res.stdout


# Backend-independent checks (run once; the parametrize above still applies, so ignore backend).


def test_truncate_keeps_head_and_tail(backend: str) -> None:
    text = "A" * 100 + "B" * 100
    out = truncate(text, limit=50)
    assert out.startswith("A" * 25) and out.endswith("B" * 25) and "truncated 150" in out


def test_local_backend_requires_opt_in(backend: str) -> None:
    with pytest.raises(SandboxError, match="allow_unsafe_local"):
        create_sandbox(SandboxConfig(backend="local"), network=False)

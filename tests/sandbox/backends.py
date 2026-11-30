"""Backend parametrization shared by sandbox and executor tests.

local  — always on macOS (network blocked with sandbox-exec).
docker — needs a running Docker daemon and the built image
         (`physforge sandbox build --backend docker`).
e2b    — needs E2B_API_KEY and the built template; marked `live` (costs money).
"""

from __future__ import annotations

import pytest

from physforge.config import SandboxConfig
from physforge.sandbox import Sandbox, create_sandbox
from physforge.sandbox.docker_sandbox import DockerSandbox
from physforge.sandbox.e2b_sandbox import E2BSandbox
from physforge.sandbox.local_sandbox import LocalSandbox

DOCKER_IMAGE = SandboxConfig().docker_image


def _docker_ready() -> bool:
    if not DockerSandbox.available():
        return False
    try:
        import docker

        docker.from_env().images.get(DOCKER_IMAGE)
        return True
    except Exception:
        return False


BACKENDS = [
    pytest.param(
        "local",
        marks=pytest.mark.skipif(
            not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec"
        ),
    ),
    pytest.param(
        "docker",
        marks=pytest.mark.skipif(
            not _docker_ready(), reason=f"no Docker daemon or image {DOCKER_IMAGE} not built"
        ),
    ),
    pytest.param(
        "e2b",
        marks=[
            pytest.mark.live,
            pytest.mark.skipif(not E2BSandbox.available(), reason="E2B_API_KEY not set"),
        ],
    ),
]


def make_sandbox(backend: str, *, network: bool = False, timeout_s: int = 60) -> Sandbox:
    cfg = SandboxConfig(backend=backend, allow_unsafe_local=True, timeout_s=timeout_s)  # type: ignore[arg-type]
    return create_sandbox(cfg, network=network)

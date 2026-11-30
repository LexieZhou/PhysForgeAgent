"""Create a sandbox for the configured backend."""

from __future__ import annotations

from physforge.config import SandboxConfig
from physforge.sandbox.base import Sandbox, SandboxError


def create_sandbox(cfg: SandboxConfig, *, network: bool) -> Sandbox:
    """Return an unstarted sandbox; use it as ``async with create_sandbox(...) as sb``."""
    if cfg.backend == "e2b":
        from physforge.sandbox.e2b_sandbox import E2BSandbox

        return E2BSandbox(
            network=network,
            template=cfg.e2b_template,
            memory_mb=cfg.memory_mb,
            cpus=cfg.cpus,
            default_timeout_s=cfg.timeout_s,
        )
    if cfg.backend == "docker":
        from physforge.sandbox.docker_sandbox import DockerSandbox

        return DockerSandbox(
            network=network,
            image=cfg.docker_image,
            memory_mb=cfg.memory_mb,
            cpus=cfg.cpus,
            default_timeout_s=cfg.timeout_s,
        )
    if cfg.backend == "local":
        if not cfg.allow_unsafe_local:
            raise SandboxError(
                "sandbox.backend=local runs code without isolation; set "
                "sandbox.allow_unsafe_local=true only for trusted code in development"
            )
        from physforge.sandbox.local_sandbox import LocalSandbox

        return LocalSandbox(network=network, default_timeout_s=cfg.timeout_s)
    raise SandboxError(f"unknown sandbox backend {cfg.backend!r}")

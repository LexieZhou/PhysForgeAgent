"""Code-execution sandboxes (E2B default, Docker for local development, local for tests)."""

from physforge.sandbox.base import ExecResult, Sandbox, SandboxError
from physforge.sandbox.factory import create_sandbox

__all__ = ["ExecResult", "Sandbox", "SandboxError", "create_sandbox"]

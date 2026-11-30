"""Build the sandbox image (Docker) or template (E2B) from ``image/requirements.txt``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

IMAGE_DIR = Path(__file__).parent / "image"
REQUIREMENTS = IMAGE_DIR / "requirements.txt"


def requirements() -> list[str]:
    lines = REQUIREMENTS.read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def build_docker_image(tag: str, log: Callable[[str], None] = print) -> None:
    import docker

    client = docker.from_env()
    log(f"building docker image {tag} from {IMAGE_DIR} ...")
    try:
        _, logs = client.images.build(path=str(IMAGE_DIR), tag=tag, rm=True)
    except docker.errors.DockerException as e:
        if "docker-credential-" in str(e):
            raise RuntimeError(
                f"{e}\n~/.docker/config.json names a credential helper that is not installed "
                '(often "credsStore": "desktop" left over from Docker Desktop); remove that '
                "entry or install the helper, then retry"
            ) from e
        raise
    for entry in logs:
        if isinstance(entry, dict) and (line := entry.get("stream", "").rstrip()):
            log(line)
    log(f"built {tag}")


def build_e2b_template(
    alias: str, *, cpu_count: int, memory_mb: int, log: Callable[[str], None] = print
) -> None:
    from e2b import Template

    template = (
        Template()
        .from_python_image("3.12")
        .pip_install(requirements())
        .run_cmd("mkdir -p /work && chmod 1777 /work", user="root")
        .set_workdir("/work")
    )
    log(f"building E2B template {alias!r} ({len(requirements())} packages) ...")
    Template.build(
        template,
        alias=alias,
        cpu_count=cpu_count,
        memory_mb=memory_mb,
        on_build_logs=lambda entry: log(str(entry)),
    )
    log(f"built E2B template {alias!r}")

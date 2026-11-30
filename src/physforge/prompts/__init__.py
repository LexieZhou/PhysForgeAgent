"""Prompt templates (Jinja2, ``*.md`` next to this file). No long prompts live in Python code.

``render(name, **ctx)`` fails on any undefined variable, so a template and its caller cannot
silently drift apart.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import jinja2

_DIR = files("physforge.prompts")


def _load(name: str) -> str:
    resource = _DIR.joinpath(name)
    if not resource.is_file():
        raise jinja2.TemplateNotFound(name)
    return resource.read_text(encoding="utf-8")


_ENV = jinja2.Environment(
    loader=jinja2.FunctionLoader(_load),
    undefined=jinja2.StrictUndefined,
    autoescape=False,  # plain-text prompts, never rendered as HTML
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=False,
)


def render(name: str, **ctx: Any) -> str:
    return _ENV.get_template(name).render(**ctx).strip() + "\n"

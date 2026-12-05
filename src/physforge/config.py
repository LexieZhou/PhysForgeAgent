"""Configuration loading and validation.

Role -> model mapping lives only in YAML (``configs/default.yaml``). Code must obtain models
through :class:`Config`, never hardcode model names.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_SUBFIELDS_PATH = PROJECT_ROOT / "configs" / "subfields.yaml"

Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Sampling params that Claude models reject; they must never be configured for a Claude role.
_CLAUDE_FORBIDDEN_PARAMS = frozenset({"temperature", "top_p", "top_k"})


class ConfigError(ValueError):
    """Raised when a configuration file is missing or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoleConfig(_Strict):
    model: str = Field(
        min_length=1, description="LiteLLM model string, e.g. anthropic/claude-opus-5-5"
    )
    effort: Effort | None = None
    max_tokens: int = Field(default=32000, gt=0)
    # None = stream for Claude models (long outputs), plain requests for others.
    stream: bool | None = None
    timeout_s: float = Field(default=900.0, gt=0)
    # Streaming only: a gap this long between chunks means a hung connection -> retry. Claude
    # streams send ping events every few seconds, so this is far above any healthy gap.
    stream_idle_timeout_s: float = Field(default=180.0, gt=0)
    max_retries: int = Field(default=4, ge=0, description="retries on rate limits / 5xx")
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_claude(self) -> bool:
        return "claude" in self.model.lower()

    @property
    def use_streaming(self) -> bool:
        return self.is_claude if self.stream is None else self.stream

    @model_validator(mode="after")
    def _check_claude_params(self) -> RoleConfig:
        if self.is_claude:
            bad = _CLAUDE_FORBIDDEN_PARAMS & self.extra_params.keys()
            if bad:
                raise ValueError(
                    f"{self.model}: Claude models reject sampling params {sorted(bad)}; remove them"
                )
            thinking = self.extra_params.get("thinking")
            if isinstance(thinking, dict) and thinking.get("type") == "disabled":
                raise ValueError(f"{self.model}: thinking cannot be disabled on this model")
        return self


class RolesConfig(_Strict):
    constructor: RoleConfig
    solver: RoleConfig
    attributor: RoleConfig
    strong_solver: RoleConfig

    @model_validator(mode="after")
    def _solvers_differ_from_constructor(self) -> RolesConfig:
        for name in ("solver", "strong_solver"):
            role: RoleConfig = getattr(self, name)
            if role.model == self.constructor.model:
                raise ValueError(
                    f"roles.{name}.model must differ from roles.constructor.model "
                    f"(both are {role.model!r}); the solver must be independent of the constructor"
                )
        return self


class ModelPrice(_Strict):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0)
    cache_write_per_mtok: float | None = Field(default=None, ge=0)


class BudgetConfig(_Strict):
    max_usd_per_challenge: float = Field(default=20.0, gt=0)
    price_overrides: dict[str, ModelPrice] = Field(default_factory=dict)


class SandboxConfig(_Strict):
    # e2b (default) and docker isolate code; local runs it without isolation
    # (trusted code only: development and tests).
    backend: Literal["e2b", "docker", "local"] = "e2b"
    allow_unsafe_local: bool = False
    e2b_template: str = "physforge-sandbox"
    docker_image: str = "physforge-sandbox:latest"
    timeout_s: int = Field(default=120, gt=0)
    memory_mb: int = Field(default=2048, gt=0)
    cpus: float = Field(default=2.0, gt=0)


class PipelineConfig(_Strict):
    max_rounds: int = Field(default=3, ge=1)
    max_reissue: int = Field(default=1, ge=0)
    max_schema_retries: int = Field(default=3, ge=0)
    min_checkpoints: int = Field(default=2, ge=1)
    max_checkpoints: int = Field(default=4, ge=1)
    max_search_attempts: int = Field(default=20, ge=1)
    solver_max_turns: int = Field(default=40, ge=1)
    agent_max_turns: int = Field(default=60, ge=1)

    @model_validator(mode="after")
    def _checkpoint_range(self) -> PipelineConfig:
        if self.min_checkpoints > self.max_checkpoints:
            raise ValueError("pipeline.min_checkpoints must be <= pipeline.max_checkpoints")
        return self


class SourcesConfig(_Strict):
    """Paper sources (arXiv). arXiv asks clients to wait >= 3 s between requests."""

    arxiv_delay_s: float = Field(default=3.0, ge=0)
    http_timeout_s: float = Field(default=60.0, gt=0)
    max_download_mb: float = Field(default=50.0, gt=0)
    max_extracted_mb: float = Field(default=50.0, gt=0)
    pdf_timeout_s: float = Field(default=120.0, gt=0)
    # Waits before retrying when arXiv refuses or fails (403/429/5xx, network down); after the
    # last one the error propagates and the stage fails as an infrastructure error.
    unavailable_backoff_s: list[float] = Field(default_factory=lambda: [30.0, 120.0])
    # Metadata from the arxiv.org/abs page when the Atom API (export.arxiv.org) refuses us.
    abs_page_fallback: bool = True
    # OpenAlex (paper search for S1). An API key, if any, comes from $OPENALEX_API_KEY.
    openalex_url: str = "https://api.openalex.org"
    openalex_delay_s: float = Field(default=0.2, ge=0)


class AnchorsConfig(_Strict):
    """S1 anchor discovery: thresholds for the deterministic halves of the six checks."""

    min_numbered_equations: int = Field(default=10, ge=1, description="substance threshold")
    min_pages: int = Field(default=3, ge=1, description="substance: shorter papers are rejected")
    allow_pdf: bool = Field(
        default=True, description="accept PDF-only papers (parseable_format passes, downgraded)"
    )
    require_published: bool = Field(
        default=False, description="veracity: require a journal-ref or DOI"
    )
    # Where S1 searches for candidates. "openalex": OpenAlex works indexed in arXiv (search only;
    # metadata, categories and sources still come from arXiv). "arxiv": the arXiv Atom API.
    search_backend: Literal["openalex", "arxiv"] = "openalex"
    search_max_results: int = Field(default=25, ge=1, le=100)
    max_section_chars: int = Field(default=12000, ge=1000, description="read_section page size")
    recent_scenarios_k: int = Field(default=20, ge=0)
    max_judgments_per_candidate: int = Field(default=2, ge=1)


class ProbeConfig(_Strict):
    """S2 difficulty probe: a solver attempts Run A on each validated submission; a solved one is
    sent back to the constructor to be hardened."""

    enabled: bool = False
    role: Literal["solver", "strong_solver"] = Field(
        default="solver", description="the solver role that probes"
    )
    max_hardening_rounds: int = Field(
        default=2, ge=0, description="times a solved challenge is sent back to be hardened"
    )
    extra_turns_per_round: int = Field(
        default=30, ge=0, description="constructor turns added per hardening round"
    )
    if_still_solved: Literal["accept", "reject"] = Field(
        default="accept", description="after the last round: keep (flagged) or fail S2"
    )
    max_feedback_chars: int = Field(
        default=4000, ge=500, description="cap on each solver excerpt shown to the constructor"
    )
    retries_without_submission: int = Field(
        default=1,
        ge=0,
        description="re-probes when the probe solver submits nothing (truncated, out of turns): "
        "no submission says nothing about difficulty",
    )


class ConstructConfig(_Strict):
    """S2 challenge construction."""

    max_paper_chars: int = Field(
        default=150_000, ge=10_000, description="paper text shown in full up to this size"
    )
    max_section_chars: int = Field(default=12000, ge=1000, description="read_section page size")
    max_invalid_submissions: int = Field(default=5, ge=1)
    recent_scenarios_k: int = Field(default=20, ge=0)
    probe: ProbeConfig = Field(default_factory=ProbeConfig)


class PathsConfig(_Strict):
    runs_dir: Path = Path("runs")
    pools_dir: Path = Path("pools")
    data_dir: Path = Path("data")
    cache_dir: Path = Path("data/cache")

    def resolved(self, root: Path) -> PathsConfig:
        """Return a copy with relative paths resolved against ``root``."""

        def fix(p: Path) -> Path:
            return p if p.is_absolute() else (root / p).resolve()

        return PathsConfig(
            runs_dir=fix(self.runs_dir),
            pools_dir=fix(self.pools_dir),
            data_dir=fix(self.data_dir),
            cache_dir=fix(self.cache_dir),
        )


class SubfieldConfig(_Strict):
    arxiv_categories: list[str] = Field(min_length=1)
    description: str = ""


class Config(_Strict):
    roles: RolesConfig
    budget: BudgetConfig = BudgetConfig()
    sandbox: SandboxConfig = SandboxConfig()
    pipeline: PipelineConfig = PipelineConfig()
    sources: SourcesConfig = SourcesConfig()
    anchors: AnchorsConfig = AnchorsConfig()
    construction: ConstructConfig = ConstructConfig()
    paths: PathsConfig = PathsConfig()
    subfields: dict[str, SubfieldConfig] = Field(default_factory=dict)

    def subfield(self, name: str) -> SubfieldConfig:
        try:
            return self.subfields[name]
        except KeyError:
            known = ", ".join(sorted(self.subfields)) or "<none>"
            raise ConfigError(f"unknown subfield {name!r}; known subfields: {known}") from None


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def load_config(
    path: Path | str | None = None,
    subfields_path: Path | str | None = None,
) -> Config:
    """Load and validate the configuration.

    ``path`` defaults to ``$PHYSFORGE_CONFIG`` or ``configs/default.yaml``. Relative paths in the
    ``paths`` section are resolved against the project root (the parent of the config directory).
    """
    cfg_path = Path(path or os.environ.get("PHYSFORGE_CONFIG") or DEFAULT_CONFIG_PATH).resolve()
    sub_path = Path(subfields_path or cfg_path.parent / "subfields.yaml").resolve()

    data = _read_yaml(cfg_path)
    if "subfields" not in data and sub_path.is_file():
        data["subfields"] = _read_yaml(sub_path).get("subfields", {})

    try:
        cfg = Config.model_validate(data)
    except ValueError as e:  # pydantic.ValidationError subclasses ValueError
        raise ConfigError(f"invalid config {cfg_path}:\n{e}") from e

    return cfg.model_copy(update={"paths": cfg.paths.resolved(cfg_path.parent.parent)})

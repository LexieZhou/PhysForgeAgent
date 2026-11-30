from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from physforge.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ConfigError,
    RoleConfig,
    load_config,
)


def _write_config(tmp_path: Path, mutate) -> Path:  # type: ignore[no-untyped-def]
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    mutate(data)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    path = cfg_dir / "default.yaml"
    path.write_text(yaml.safe_dump(data))
    (cfg_dir / "subfields.yaml").write_text(
        (PROJECT_ROOT / "configs" / "subfields.yaml").read_text()
    )
    return path


def test_default_config_loads() -> None:
    cfg = load_config()
    assert cfg.roles.constructor.model != cfg.roles.solver.model
    assert cfg.budget.max_usd_per_challenge == 20.0
    assert cfg.pipeline.max_rounds == 3
    assert cfg.pipeline.max_reissue == 1


def test_default_subfields_loaded() -> None:
    cfg = load_config()
    assert cfg.subfield("quant-ph").arxiv_categories == ["quant-ph"]
    assert cfg.subfield("stat-mech").arxiv_categories == ["cond-mat.stat-mech"]


def test_unknown_subfield_raises() -> None:
    with pytest.raises(ConfigError, match="unknown subfield"):
        load_config().subfield("string-theory")


def test_paths_resolved_against_project_root(tmp_path: Path) -> None:
    path = _write_config(tmp_path, lambda d: None)
    cfg = load_config(path)
    assert cfg.paths.runs_dir == (tmp_path / "runs").resolve()
    assert cfg.paths.cache_dir == (tmp_path / "data" / "cache").resolve()


@pytest.mark.parametrize("role", ["solver", "strong_solver"])
def test_solver_same_model_as_constructor_rejected(tmp_path: Path, role: str) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["roles"][role]["model"] = d["roles"]["constructor"]["model"]

    with pytest.raises(ConfigError, match=r"must differ from roles\.constructor\.model"):
        load_config(_write_config(tmp_path, mutate))


@pytest.mark.parametrize("param", ["temperature", "top_p", "top_k"])
def test_claude_sampling_params_rejected(param: str) -> None:
    with pytest.raises(ValueError, match="reject sampling params"):
        RoleConfig(model="anthropic/claude-opus-5-5", extra_params={param: 0.5})


def test_claude_disabled_thinking_rejected() -> None:
    with pytest.raises(ValueError, match="thinking cannot be disabled"):
        RoleConfig(
            model="anthropic/claude-opus-5-5", extra_params={"thinking": {"type": "disabled"}}
        )


def test_non_claude_may_set_temperature() -> None:
    role = RoleConfig(model="openai/gpt-5.5", extra_params={"temperature": 0.2})
    assert not role.is_claude


def test_unknown_key_rejected(tmp_path: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["pipeline"]["max_roundz"] = 5

    with pytest.raises(ConfigError, match="max_roundz"):
        load_config(_write_config(tmp_path, mutate))


def test_checkpoint_range_validated(tmp_path: Path) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["pipeline"]["min_checkpoints"] = 5

    with pytest.raises(ConfigError, match="min_checkpoints"):
        load_config(_write_config(tmp_path, mutate))


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_env_var_selects_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def mutate(d: dict) -> None:  # type: ignore[type-arg]
        d["budget"]["max_usd_per_challenge"] = 7.5

    monkeypatch.setenv("PHYSFORGE_CONFIG", str(_write_config(tmp_path, mutate)))
    assert load_config().budget.max_usd_per_challenge == 7.5


def test_dev_config_loads_and_keeps_solver_independent():
    from physforge.config import DEFAULT_CONFIG_PATH

    cfg = load_config(DEFAULT_CONFIG_PATH.parent / "dev.yaml")
    assert cfg.roles.solver.model != cfg.roles.constructor.model
    assert cfg.roles.strong_solver.model != cfg.roles.constructor.model
    assert cfg.subfields  # subfields.yaml is merged for any config in configs/
    for role in ("constructor", "solver", "attributor", "strong_solver"):
        assert getattr(cfg.roles, role).model in cfg.budget.price_overrides


@pytest.mark.parametrize("name", ["default.yaml", "dev.yaml"])
def test_price_overrides_match_published_price_list(name: str):
    from physforge.config import DEFAULT_CONFIG_PATH
    from tests.price_list import PRICE_LIST

    cfg = load_config(DEFAULT_CONFIG_PATH.parent / name)
    for model, price in cfg.budget.price_overrides.items():
        listed = PRICE_LIST.get(model)
        if listed is None:
            continue  # placeholder models (e.g. the default solver) are not price-checked
        assert (
            price.input_per_mtok,
            price.output_per_mtok,
            price.cache_read_per_mtok,
            price.cache_write_per_mtok,
        ) == (listed["input"], listed["output"], listed["cache_read"], listed["cache_write"]), model

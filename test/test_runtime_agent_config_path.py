"""Tests for runtime agents.yaml injection via AGENT_CONFIG_PATH."""

from __future__ import annotations

from pathlib import Path
import textwrap

import pytest

from agent.events import AgentType
from agent.session import Session
from api.main import create_app
from config.agent_config_loader import AgentConfigLoader
from config.application_bootstrap import ApplicationBootstrap, bootstrap_application
from config.loader import get_agents_yaml_path, load_config
from customagents.factory import AgentFactory
from utils.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_factory_and_env(monkeypatch):
    monkeypatch.delenv("AGENT_CONFIG_PATH", raising=False)
    AgentFactory.reset_components()
    yield
    AgentFactory.reset_components()


def _write_yaml(path: Path, content: str) -> Path:
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")
    return path


def test_default_path_unchanged_when_env_unset():
    resolved = get_agents_yaml_path(cwd=REPO_ROOT)
    assert resolved == REPO_ROOT / "agents.yaml"

    config = load_config(cwd=REPO_ROOT)
    assert "clinical_model" in config.models.definitions

    loader = AgentConfigLoader(
        config,
        base_dir=REPO_ROOT,
        known_agents=AgentFactory.known_agent_names(),
    )
    res = loader.load()
    assert "doc" in res.enabled_agents
    assert "clinical_extraction" in res.enabled_agents


def test_external_agent_config_path_used_by_loader_and_agent_config_loader(
    tmp_path, monkeypatch
):
    ext_yaml = _write_yaml(
        tmp_path / "custom-agents.yaml",
        """
        models:
          clinical_model:
            provider: openai
            name: gpt-4.1-mini
            temperature: 0.05
        agents:
          doc: { enabled: true }
          soap: { enabled: false }
        memory:
          enabled: false
        evaluation:
          enabled: false
        """,
    )
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(ext_yaml))

    assert get_agents_yaml_path(cwd=REPO_ROOT) == ext_yaml.resolve()

    config = load_config(cwd=REPO_ROOT)
    assert list(config.models.definitions.keys()) == ["clinical_model"]
    assert config.models.definitions["clinical_model"].name == "gpt-4.1-mini"
    assert config.resolve_agent_config("doc").enabled is True
    assert config.resolve_agent_config("soap").enabled is False

    loader = AgentConfigLoader(
        config,
        base_dir=REPO_ROOT,
        known_agents=AgentFactory.known_agent_names(),
    )
    resolved = loader.load()
    assert list(resolved.enabled_agents.keys()) == ["doc"]
    assert resolved.model_registry.get("clinical_model").name == "gpt-4.1-mini"


def test_relative_agent_config_path_resolves_against_cwd(tmp_path, monkeypatch):
    sub = tmp_path / "configs"
    sub.mkdir()
    ext_yaml = _write_yaml(
        sub / "agents.prod.yaml",
        """
        models:
          clinical_model:
            provider: openai
            name: gpt-4.1
            temperature: 0.1
        agents:
          doc: { enabled: true }
        """,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_CONFIG_PATH", "configs/agents.prod.yaml")

    assert get_agents_yaml_path() == ext_yaml.resolve()


def test_missing_or_invalid_agent_config_path_raises_config_error(tmp_path, monkeypatch):
    missing = tmp_path / "does-not-exist.yaml"
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(missing))

    with pytest.raises(ConfigError, match="AGENT_CONFIG_PATH"):
        get_agents_yaml_path(cwd=REPO_ROOT)

    with pytest.raises(ConfigError, match="AGENT_CONFIG_PATH"):
        load_config(cwd=REPO_ROOT)

    bad_yaml = _write_yaml(tmp_path / "bad.yaml", "models: [unclosed")
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(bad_yaml))
    with pytest.raises(ConfigError):
        ApplicationBootstrap(base_dir=REPO_ROOT).run()


def test_config_provider_reuses_bootstrap_resolved_without_duplicate_loading(
    tmp_path, monkeypatch
):
    ext_yaml = _write_yaml(
        tmp_path / "agents.doc-only.yaml",
        """
        models:
          clinical_model:
            provider: openai
            name: gpt-4.1
            temperature: 0.1
          fast_model:
            provider: openai
            name: gpt-4.1-mini
            temperature: 0.2
        agents:
          doc: { enabled: true }
          soap: { enabled: false }
        """,
    )
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(ext_yaml))

    load_calls = 0
    orig_load = AgentConfigLoader.load

    def counting_load(self):
        nonlocal load_calls
        load_calls += 1
        return orig_load(self)

    monkeypatch.setattr(AgentConfigLoader, "load", counting_load)

    state = bootstrap_application(base_dir=REPO_ROOT)
    assert load_calls == 1

    session = Session(state.config)
    doc_agent = AgentFactory.create(AgentType.DOC, state.config, session)
    assert doc_agent is not None
    # Request-time AgentFactory.create() must reuse startup ResolvedAgentConfig.
    assert load_calls == 1

    with pytest.raises(ConfigError, match="disabled"):
        AgentFactory.create(AgentType.SOAP, state.config, session)
    assert load_calls == 1


def test_router_gating_respects_external_agent_config_path(tmp_path, monkeypatch):
    ext_yaml = _write_yaml(
        tmp_path / "agents.report-only.yaml",
        """
        models:
          clinical_model:
            provider: openai
            name: gpt-4.1
            temperature: 0.1
        agents:
          doc: { enabled: false }
          soap: { enabled: true }
          assessment: { enabled: true }
          clinical_extraction: { enabled: true }
        """,
    )
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(ext_yaml))

    state = bootstrap_application(base_dir=REPO_ROOT)
    app = create_app(state)
    paths = set(app.openapi()["paths"].keys())

    assert "/api/agent/soap" in paths
    assert "/api/agent/assessment" in paths
    assert "/api/agent/clinical-extraction" in paths
    assert "/api/agent/consultation-workflow" in paths
    assert "/api/agent/doc" not in paths
    assert "/api/agent/pha" not in paths

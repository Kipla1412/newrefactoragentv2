"""The EHR agent must see MCP tools only.

It previously had no ``tools`` entry, so ``ToolRegistry.get_tools()`` was
unrestricted and the agent could see the builtin tools as well — ``wiki_search``,
``neo4j_query``, ``memory``, ``jina_embedding``, ``medical_document_search``. An
EHR retrieval agent reaching for the wiki instead of the FHIR server is a real
failure mode, not a cosmetic one.

``tools: [mcp]`` is the framework's pseudo-tool name, expanded to every MCP-kind
tool present at run time. That matters because the FHIR tools only exist after the
MCP server connects, so they cannot be listed by name in the config.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config.agent_config_loader import AgentConfigLoader
from config.loader import load_config
from customagents.composition import ToolResolver, default_pseudo_tools

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(PROJECT_ROOT)


class TestEhrToolScope:
    def test_the_ehr_agent_configures_the_mcp_pseudo_tool(self, config):
        ehr = AgentConfigLoader(config).load_agent("ehr")

        assert ehr is not None
        assert ehr.tools == ["mcp"], (
            "without this the agent's tools are unrestricted"
        )

    def test_it_resolves_to_no_builtin_tools(self, config):
        """At startup no MCP tool exists, so the resolved set is empty.

        Empty is the correct answer here: it proves the builtins are excluded.
        If this returns wiki_search/neo4j_query, the scope is not applied.
        """
        from agent.session import Session
        from tools.discovery import ToolDiscoveryManager

        session = Session(config)
        ToolDiscoveryManager(config, session.tool_registry).discover_all()

        builtin_names = {
            tool.name for tool in session.tool_registry.get_tools()
        }
        assert builtin_names, "the builtins should be discoverable"

        ehr = AgentConfigLoader(config).load_agent("ehr")
        resolved = ToolResolver(pseudo_tools=default_pseudo_tools()).resolve(
            "ehr", ehr, config, session
        )

        resolved_names = {tool.name for tool in (resolved or [])}
        assert resolved_names.isdisjoint(builtin_names), (
            f"the EHR agent must not see builtins, got {resolved_names}"
        )

    def test_it_keeps_mcp_tools_when_they_exist(self, config):
        """A registered MCP tool is included; a builtin still is not."""
        from agent.session import Session
        from tools.discovery import ToolDiscoveryManager
        from tools.base import ToolKind

        session = Session(config)
        ToolDiscoveryManager(config, session.tool_registry).discover_all()

        mcp_tool = _StubTool("fhir__get_patient_core_by_id", ToolKind.MCP)
        session.tool_registry.register_mcp(mcp_tool)

        ehr = AgentConfigLoader(config).load_agent("ehr")
        resolved = ToolResolver(pseudo_tools=default_pseudo_tools()).resolve(
            "ehr", ehr, config, session
        )

        names = {tool.name for tool in (resolved or [])}
        assert "fhir__get_patient_core_by_id" in names
        assert "wiki_search" not in names


class _StubTool:
    """Minimal Tool surface the resolver reads."""

    def __init__(self, name: str, kind) -> None:
        self.name = name
        self.kind = kind

    def to_openai_schema(self) -> dict:
        return {"name": self.name, "description": "", "parameters": {}}
